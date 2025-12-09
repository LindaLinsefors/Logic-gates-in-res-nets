# %%
# Setup for L1_smal.py

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import wandb
import setup
import importlib
import seaborn as sns
import numpy as np

importlib.reload(setup)
from setup import (ResNet, LogicGates, HyperParameters,Trainer, ResidualBlock,
                   _show_matrix, combine_linear, 
                   save, list_saves, load,
                   show_resnet_L1, 
                   several_ouptupt_featueres_contur_plots,
                   all_ouptupt_featueres_contur_plots,
                   get_active_relus,
                   show_matrix,
                   rwg,
                   )


torch.set_default_device("cuda") # Set default device

wandb.login() # Login to wandb

group = 'Res L1'

# all files have the same gates
all_files = list_saves(group)
all_files = [f for f in all_files if 'T80_' in f]

# %%
'''
T = 80
D = 50
gates = load(group, all_files[0]).gates

for tu in [0, 0.01, 0.1]:
    for H in [50]:
        hp = HyperParameters(T=T, D=D, H=H, L=1, nai=3, tu=tu,
                            bs=2048, lr=0.001, wd=0.01, ntype='resnet', gtype='mixed')
        trainer = Trainer(hp, group=group, gates=gates)
        trainer.train(steps=500, log_interval=10)
        save(trainer)
        trainer.train(steps=5000, log_interval=100)
        save(trainer)
        trainer.train(steps=15000, log_interval=100)
        save(trainer)
        trainer.train(steps=15000, log_interval=100)
        save(trainer)
'''
# %%
D = 50
H = 50
tu = 0

for T in [20,40]:
    hp = HyperParameters(T=T, D=D, H=H, L=1, nai=3, tu=tu, 
                        bs=2048, lr=0.001, wd=0.01, ntype='resnet', gtype='mixed')
    
    gates = LogicGates(T=T, gtype='mixed')
    trainer = Trainer(hp, group=group, gates=gates)
    trainer.train(steps=500, log_interval=10)
    save(trainer)
    trainer.train(steps=5000, log_interval=100)
    save(trainer)
    trainer.train(steps=15000, log_interval=100)
    save(trainer)
    trainer.train(steps=15000, log_interval=100)
    save(trainer)
# %%
# %%
trainer = load(group, 'T80_D50_H50_L1_nai3_tu0_bs2048_wd0.01_lr0.001_s35500_uzc41mk8')
# %%
trainer.train(steps=50000, log_interval=100)
save(trainer)
trainer.train(steps=50000, log_interval=100)
save(trainer)
trainer.train(steps=50000, log_interval=100)
save(trainer)



# %%

files = [f for f in all_files if '_H50_' in f and '_s35500_' in f]
trainers = [load(group, f) for f in files]
trainers = sorted(trainers, key=lambda tr: tr.hp.tu)


# %%
for tr in trainers:
    print(f'Target uncertainty {tr.hp.tu}')
    show_resnet_L1(tr)

# %%

for tr in trainers:
    several_ouptupt_featueres_contur_plots(tr, title=f'tu = {tr.hp.tu}')

# %%
tr = trainers[-1]

out_features = torch.arange(0, tr.hp.T)

list_same = []
list_always_on = []
list_agree = []
relus_used_by_output = []

and_profile = torch.tensor([True, False, False, False])
or_profile = torch.tensor([True, True, True, False])
first_profile = torch.tensor([True, True, False, False])
only_first_profile = torch.tensor([False, True, False, False])
second_profile = torch.tensor([True, False, True, False])
only_second_profile = torch.tensor([False, False, True, False])
profile_types = [(1., and_profile, 'AND'),
            (2., or_profile, 'OR'),
            (3., first_profile, 'First'),
            (4., only_first_profile, 'Only First'),
            (5., second_profile, 'Second'),
            (6., only_second_profile, 'Only Second'),]

def get_profile(on_profile):
    off_profile = ~on_profile
    for p in profile_types:
        if off_profile.equal(p[1]):
            return p[0]
    print(off_profile)
    return 7.

profiles = torch.zeros(tr.hp.T, tr.hp.H)

for of in out_features:
    input = torch.zeros(4, tr.hp.T)
    input[(0,1), tr.gates.first_inputs[of]] = 1
    input[(0,2), tr.gates.second_inputs[of]] = 1
    target = tr.gates.forward(input.T).T[:, of]
    with torch.no_grad():
        output = tr.model(input)[:, of]
    active_relus = get_active_relus(tr, input)[0]

    same = (active_relus[0][None,:] == active_relus[1:]).all(dim=0)
    always_on = active_relus.all(dim=0)
    agree = (same == always_on).all()

    if agree == False:
        print('Disagreement between always on and same!')
    else:
        relus_used_by_output.append(~same)
        for relu, used in enumerate(~same):
            if used:
                profiles[of, relu] = get_profile(active_relus[:, relu])

    list_same.append(same)
    list_always_on.append(always_on)
    list_agree.append(agree)

relus_used_by_output = torch.stack(relus_used_by_output)


relus_per_output = relus_used_by_output.sum(dim=1)
outputs_per_relu = relus_used_by_output.sum(dim=0)

# %%

plt.subplot(1,2,1)
plt.hist(relus_per_output.cpu(), bins=30)
plt.xlabel('Number of relus used by output feature')
plt.ylabel('Number of output features')
plt.title('Relus per output feature')

plt.subplot(1,2,2)
plt.hist(outputs_per_relu.cpu(), bins=30)
plt.xlabel('Number of output features using ReLU')
plt.ylabel('Number of ReLUs')
plt.title('Output features per ReLU')

plt.show()




# %%
relus = []
outputs = []

relus_and_or = []
outputs_and_or = []

relus_only_one = []
outputs_only_one = []

relus_side = []
outputs_side = []

for relu in range(tr.hp.H):
    for output in range(tr.hp.T):
        if relus_used_by_output[output, relu]:            
            relus.append(relu + 0.5)
            outputs.append(output + 0.5)

            p = profiles[output, relu]
            if p == 1. or p == 2.:
                relus_and_or.append(relu + 0.5)
                outputs_and_or.append(output + 0.5)
            elif p == 4. or p ==6.:
                relus_only_one.append(relu + 0.5)
                outputs_only_one.append(output + 0.5)
            elif p ==3. or p==5.:
                relus_side.append(relu + 0.5)
                outputs_side.append(output + 0.5)



plt.figure(figsize=(12,10))
_show_matrix(relu_to_output.weight.data.T.cpu(), color=rwg)
plt.plot(outputs_only_one, relus_only_one, marker='o', linestyle='None', 
         markerfacecolor='white', markeredgecolor='black', markersize=5)
plt.plot(outputs_and_or, relus_and_or, marker='s', linestyle='None', 
         markerfacecolor='yellow', markeredgecolor='black', markersize=5)
plt.plot(outputs_side, relus_side, marker='^', linestyle='None', 
         markerfacecolor='cyan', markeredgecolor='black', markersize=5)

plt.grid(True)
plt.ylabel('ReLU')
plt.xlabel('Output')
plt.show()
# %%

for pt in profile_types:
    print(f'{pt[2]}: {(profiles == pt[0]).sum().item()}')
print(f'Other: {(profiles == 7.).sum().item()}')
# %%

files = [f for f in all_files if '_s35500_' in f]
for f in files:
    print(f)

for f in files:
    tr = load(group, f)
    print(f)
    show_resnet_L1(tr)

'''
Notes:
- H = 50
    - tu = 0: 
        - Non-sparse
        - Mostly red, Mostly green, Red
    - tu = 0.01:
        - Sparse
        - Mixed, Mostly green, Mixed
    - tu = 0.1:
        - Sparse
        - Mostly red, Green, Mixed
- H = 100
    - tu = 0:
        - Non-sparse
        - Mostly red, Green, Mostly red
    - tu = 0.01:
        - Sparse
        - Mostly red, Mostly green, Mixed
    - tu = 0.1:
        - Sparse
        - Mostly red, Mostly green, Mixed
- H = 200
    - tu = 0:
        - Non-sparse
        - Mostly red, Mostly green, Mostly red
    - tu = 0.01:
        - Sparse
        - Mixed, Mostly green, Mixed
    - tu = 0.1:
        - Sparse
        - Mostly red, Mostly green, Mixed

'''

# %%
files = [f for f in all_files if 'T80_D50_H50_L1_nai3_tu0_' in f]

for f in files:
    print(f)

trainers = [load(group, f) for f in files]
trainers = sorted(trainers, key=lambda tr: tr.current_step)

for tr in trainers:
    print(f'Step {tr.current_step}')
    show_resnet_L1(tr)# %%

# %%

all_files = list_saves(group)
files = [f for f in all_files if '_D50_H50_L1_nai3_tu0_' in f and '_s35500_' in f]
for f in files:
    print(f)

trainers = [load(group, f) for f in files]
trainers = sorted(trainers, key=lambda tr: tr.hp.T)
for tr in trainers:
    print(f'T = {tr.hp.T}')
    show_resnet_L1(tr)

# %%

for f in files:
    tr = load(group, f)
    print(f'T = {tr.hp.T}')
    show_resnet_L1(tr)
# %%
files = [f for f in all_files if '_uzc41mk8' in f]
for f in files:
    print(f)


# %%
import matplotlib.colors as mcolors

plt.figure(figsize=(12,9))
for j, f in enumerate(files):
    trainer = load(group, f)

    with torch.no_grad():
        to_relus = combine_linear(trainer.model.input_layer, trainer.model.hidden_layers[0].layer[0])
        from_relus = combine_linear(trainer.model.hidden_layers[0].layer[2], trainer.model.output_layer)


    for i, gate_type in enumerate(['AND', 'OR', 'XOR']):

        plt.subplot(3,3,3*j + i +1)

        if gate_type == 'AND':
            indices = trainer.gates.and_indices
        elif gate_type == 'OR':
            indices = trainer.gates.or_indices
        elif gate_type == 'XOR':
            indices = trainer.gates.xor_indices

        for output in indices:
            inputs = [trainer.gates.first_inputs[output].item(), trainer.gates.second_inputs[output].item()]

            first_input_weights = to_relus.weight.data[:,inputs[0]].cpu()
            second_input_weights = to_relus.weight.data[:,inputs[1]].cpu()
            ouptput_weights = from_relus.weight.data[output,:].cpu()

            norm = mcolors.TwoSlopeNorm(vmin=ouptput_weights.min(), vmax=ouptput_weights.max(), vcenter=0)
            plt.scatter(first_input_weights, second_input_weights, c=ouptput_weights, 
                        norm=norm, alpha=0.03)
            
        plt.colorbar(label='Output Weights')

        plt.xlabel('First Input Weights')
        plt.ylabel('Second Input Weights')
        plt.title(f'{gate_type}, tu={trainer.hp.tu}')
        plt.grid(True)
        plt.axvline(0, color='black', linestyle='-')
        plt.axhline(0, color='black', linestyle='-')

plt.tight_layout()
plt.show()

# %%

all_files = list_saves(group)
files = [f for f in all_files if 'T80_D50_H50_' in f and '_s35500_' in f]
for file in files:
    print(file)
# %%
