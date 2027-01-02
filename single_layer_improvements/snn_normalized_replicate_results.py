import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from snntorch import spikegen
import math
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path


script_dir: Path = Path(__file__).parent
output_dir: Path = script_dir / "results"
output_dir.mkdir(parents=True, exist_ok=True)

# NEW (2026-12-27, Unity / 1,600 neurons): command-line options. With none given the script trains as before (400 neurons,
# 3 epochs, labels from 2,000 training images and accuracy on 1,000 test images every 100 batches). New: every run gets its own
# folder (results/<run name>/) with run.json, model.npz and a README.md listing its settings, and --final-test scores the
# trained network on all 10,000 test images, as Diehl & Cook report it.
#   python snn_normalized_replicate_results.py                                      # the original run
#   python snn_normalized_replicate_results.py --neurons 1600 --epochs 7 --final-test --templates --seed 0
#   python snn_normalized_replicate_results.py --neurons 1600 --final-test --smoke   # a few batches: does the code run?
import argparse, json, os, platform, shlex, sys
_parser = argparse.ArgumentParser(description="Diehl & Cook single-layer STDP network on MNIST")
_parser.add_argument("--neurons", type=int, default=400, help="number of excitatory neurons")
_parser.add_argument("--epochs", type=int, default=3, help="passes over the 60,000 training images (Diehl & Cook: 3 for 400 neurons, 7 for 1,600, 15 for 6,400)")
_parser.add_argument("--seed", type=int, default=None, help="random seed (default: none, as before)")
_parser.add_argument("--assign-images", type=int, default=2000, help="training images used to label the neurons at each snapshot")
_parser.add_argument("--eval-images", type=int, default=1000, help="test images scored at each snapshot")
_parser.add_argument("--snapshot-interval", type=int, default=100, help="batches between snapshots")
_parser.add_argument("--final-test", action="store_true", help="after training: label the neurons from --final-assign-images training images, then score --final-test-images test images")
_parser.add_argument("--final-assign-images", type=int, default=60000, help="training images used to label the neurons in the final test (Diehl & Cook: one pass over the training set)")
_parser.add_argument("--final-test-images", type=int, default=10000, help="test images scored in the final test")
_parser.add_argument("--templates", action="store_true", help="save every neuron's learned weights and threshold as one image at the end")
_parser.add_argument("--results-dir", default=None, help="folder that receives this run's folder, relative to this script (default: results)")
_parser.add_argument("--data-root", default=str(script_dir.parent / "data"), help="folder holding MNIST/raw (default: the repo's data/, wherever the script is run from)")
_parser.add_argument("--max-batches", type=int, default=None, help="stop each epoch after this many batches (for checks)")
_parser.add_argument("--k", type=int, default=None, help="k winners per image: no inhibition until k neurons have fired for an image, winners never inhibit each other, then every other neuron is silenced (default: off, as before)")
_parser.add_argument("--theta-plus", type=float, default=None, help="theta_plus: theta rises theta_plus / 16 mV per spike (default: the 0.05 set in excitatory_neurons)")
_parser.add_argument("--theta-tau", type=float, default=None, help="theta decay time constant in TRAINING IMAGES, e.g. 100000 (default: the 1e7 steps set in excitatory_neurons, ~914,000 images at batches of 32)")
_parser.add_argument("--shift", type=int, default=2, help="max |dx|, |dy| in pixels of the shifted test images (snapshots and final test; 0 = none), as in the two-layer script")
_parser.add_argument("--window-interval", type=int, default=100, help="batches per window of the hijacking diagnostics (100 = 3,200 images, as in hypo_1)")
_parser.add_argument("--no-hijack-plots", action="store_true", help="skip the hijacking diagnostics and their figures")
_parser.add_argument("--smoke", action="store_true", help="tiny check run: 1 epoch of 3 batches, 64-image snapshots, a 256-image final test, into results/smoke_tests")
ARGS = _parser.parse_args() if __name__ == "__main__" else _parser.parse_args([])
if ARGS.smoke:
    ARGS.epochs, ARGS.max_batches, ARGS.snapshot_interval, ARGS.window_interval = 1, 3, 2, 1
    ARGS.assign_images, ARGS.eval_images, ARGS.final_assign_images, ARGS.final_test_images = 64, 64, 256, 256
    ARGS.results_dir = "results/smoke_tests"
if ARGS.seed is not None:
    torch.manual_seed(ARGS.seed)
    np.random.seed(ARGS.seed)
HISTORY: dict = {}   # NEW: filled by train() with the accuracy curves, unassigned counts, seconds per epoch and images seen
HIJACK: dict = {}    # NEW: filled by train() with the hijacking diagnostics (saved to hijack.npz)
# Import MNIST train and test
train_dataset: datasets.MNIST = datasets.MNIST(
    root=ARGS.data_root,  # NEW: --data-root (default: the repo's data/ folder)
    train=True,
    download=True,
    transform=transforms.ToTensor() # convert images to torch tensors
)

test_dataset: datasets.MNIST = datasets.MNIST(
    root=ARGS.data_root,  # NEW: --data-root (default: the repo's data/ folder)
    train=False,
    download=True,
    transform=transforms.ToTensor() # convert images to torch tensors
)

# Load the MNIST dataset
train_loader: DataLoader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)
test_loader:  DataLoader = DataLoader(dataset=test_dataset, batch_size=32, shuffle=False)

# Small subsets of MNIST for running average
# Use 2000 images to assign labels and 1000 images to test
assign_subset = torch.utils.data.Subset(train_dataset, range(0, ARGS.assign_images))  # NEW: --assign-images (default 2000)
eval_subset   = torch.utils.data.Subset(test_dataset, range(0, ARGS.eval_images))      # NEW: --eval-images (default 1000)
snapshot_assign_loader = DataLoader(assign_subset, batch_size=512, shuffle=False)
snapshot_eval_loader   = DataLoader(eval_subset, batch_size=512, shuffle=False)

# NEW (2027-01-02): shifted test images, exactly as the two-layer script makes them (multi_layer_unshared.shifted_test_set): the
# first n test images, each translated by a fixed random (dx, dy) in [-shift, shift]^2 with zero fill, seed 1234, so both scripts
# score the same shifted digits. The snapshots use the first --eval-images of them, the final test all --final-test-images.
def shifted_test_set(n: int, shift: int, seed: int = 1234) -> torch.utils.data.TensorDataset:
    g = np.random.default_rng(seed)
    imgs = torch.stack([test_dataset[i][0] for i in range(n)])             # (n, 1, 28, 28)
    labels = torch.tensor([int(test_dataset[i][1]) for i in range(n)])
    out = torch.zeros_like(imgs)
    for i in range(n):
        dx, dy = int(g.integers(-shift, shift + 1)), int(g.integers(-shift, shift + 1))
        ys, ye = max(0, dy), min(28, 28 + dy); xs, xe = max(0, dx), min(28, 28 + dx)
        out[i, 0, ys:ye, xs:xe] = imgs[i, 0, ys - dy:ye - dy, xs - dx:xe - dx]
    return torch.utils.data.TensorDataset(out, labels)

snapshot_shifted_loader = DataLoader(shifted_test_set(ARGS.eval_images, ARGS.shift), batch_size=512, shuffle=False) if ARGS.shift > 0 else None

# EXCITATORY NEURONS
# Excitatory neurons are an entire class, but inhibitory neurons can be simulated using matrices.
class excitatory_neurons(nn.Module):
    def __init__(self, num_neurons: int = 400):  # NEW: num_neurons (was fixed at 400)
        super(excitatory_neurons, self).__init__()
        self.num_neurons: int = num_neurons  # number of excitatory neurons.
        
        # For the adaptive threshold (in mV)
        self.theta_base:  float = -52.0                # The biological firing threshold
        # CURRENT: Changed theta_plus changed from 0.5 to 0.05
        self.theta_plus:  float = 0.05                  # prev: 0.1. a penalty added to the minimum fire threshold each time a neuron fires.
        self.theta_decay: float = math.exp(-1.0 / 1e7)
        
        # State variables for leaky integrate-and-fire model. Used as memory for neuron states.
        self.v:     torch.Tensor | None = None     # self.v[i] is the ith neuron's voltage.
        self.g_e:   torch.Tensor | None = None     # self.g_e[i] is the ith neuron's excitatory conductance.
        self.g_i:   torch.Tensor | None = None     # self.g_i[i] is the ith neuron's inhibitory conductance.
        self.theta: torch.Tensor | None = (torch.ones(self.num_neurons) * self.theta_base) # the current, adaptive threshold for each neuron
        
        # Decay multipliers (tau)
        self.tau_m :   float = 100.0
        self.decay_ge: float = math.exp(-1.0 / 1.0)
        self.decay_gi: float = math.exp(-1.0 / 2.0)
        
        # Reverse potentials (in mV)
        self.E_rest: float = -65.0  # Baseline voltage for each neuron
        self.E_exc:  float = 0.0    # Ceiling for excitatory neurons
        self.E_inh:  float = -100.0 # Floor for inhibitory neurons
        
        self.decay = math.exp(-1.0 / 100)

        # NEW (--k): with k winners per image, the first k neurons to reach threshold during an image become its winners;
        # from then on only they may fire. See _k_winners and DiehlAndCookNetwork.forward (copied from the two-layer study).
        self.k_winners: int | None = None
        self.winners: torch.Tensor | None = None   # (B, N) bool: the current image's winners so far
    
    
    def reset(self, batch_size: int, device: torch.device) -> None:
        """
        Clears the memory of the neurons.
        The "neurons" come to when the variables self.v, self.theta, self.g_e, and self.g_i are interpreted together.
        Must be called before starting the time loop for a new batch of images.
        """
        self.v     = torch.ones(batch_size, self.num_neurons, device=device) * self.E_rest # shape is (batch_size, num_neurons)
        self.g_e   = torch.zeros(batch_size, self.num_neurons, device=device)
        self.g_i   = torch.zeros(batch_size, self.num_neurons, device=device)
        self.theta = self.theta.to(device) # type: ignore
        self.winners = torch.zeros(batch_size, self.num_neurons, dtype=torch.bool, device=device)  # NEW (--k): no winners yet
        # NEW: 5 ms refractory period for excitatory neurons.
        # self.refractory_timer: torch.Tensor = torch.zeros((batch_size, self.num_neurons), device=self.v.device) # type: ignore

    def forward(self, x_exc: torch.Tensor, x_inh: torch.Tensor, learning: bool = True) -> torch.Tensor:
        if self.v is None or self.theta is None:
            raise RuntimeError("Call reset() before running the forward pass.")
        
        # NEW: refractory countdown
        # self.refractory_timer = torch.clamp(self.refractory_timer - 1.0, min=0.0)
        # is_refractory = (self.refractory_timer > 0.0)
        
        self.v = self.decay * (self.v - self.E_rest) + self.E_rest
        
        if learning:
            self.theta = self.theta_base + (self.theta - self.theta_base) * self.theta_decay
        self.v += x_exc - x_inh
        
        # NEW: Bring refractory neurons back to baseline voltage.
        # self.v[is_refractory] = self.E_rest
        
        # save a copy of the voltage to plot a voltage and theta vs timesteps plot for neurons
        self.raw_v: torch.Tensor = self.v.clone()
        
        spikes: torch.Tensor = (self.v >= self.theta).float()
        # NEW (--k): only the image's winners may fire; newcomers join while there are fewer than k (see _k_winners)
        if self.k_winners:
            spikes = self._k_winners(spikes)
        # spikes[is_refractory] = 0.0  # NEW: Cannot spike during refractory period
        
        # WTA
        # competing_v = self.v.clone()
        # competing_v[spikes == 0.0] = -float("inf")
        # max_v_indices: torch.Tensor = torch.argmax(competing_v, dim=1)
        # wta_mask = torch.zeros_like(spikes)
        # wta_mask.scatter_(1, max_v_indices.unsqueeze(1), 1.0)
        # spikes = spikes * wta_mask
        
        # ones = spikes.sum(dim=1)
        # morethanone = (ones > 1).any().item()
        # if (morethanone):
        #     print("MORE THAN 1 NEURON SPIKED ON A SINGLE TIMESTEP")
        
        # NEW: Add spiked neurons into a refractory period
        # newly_spiked: torch.Tensor = (spikes == 1.0)
        # self.refractory_timer[newly_spiked] = 5.0
        self.v[spikes == 1.0] = self.E_rest
        
        if learning:
            # CURRENT: Changed .mean to .sum
            self.theta += (spikes.sum(dim=0) * self.theta_plus) / 16
            # self.theta.clamp_(max=0.0)

        return spikes

    def _k_winners(self, spikes: torch.Tensor) -> torch.Tensor:
        # NEW (--k), as in the two-layer study. An image's winners may always fire. A neuron that crosses threshold and is not
        # yet a winner joins the winners while the image has fewer than k of them; if more cross in the same millisecond than
        # there are free places, the ones with the highest potential take them. Every other crossing is dropped. Together with
        # DiehlAndCookNetwork.forward (no inhibition until the image has its k winners, and winners never inhibit each other)
        # this makes the first k neurons to reach threshold -- the k best-matching templates -- share the image.
        assert self.winners is not None and self.v is not None and self.k_winners is not None
        kmax = min(int(self.k_winners), self.num_neurons)
        free = kmax - self.winners.sum(dim=1)                                      # (B,) places left for this image
        new = (spikes > 0) & ~self.winners                                          # crossed threshold, not yet a winner
        top_v, top_i = torch.topk(self.v.masked_fill(~new, -float("inf")), kmax, dim=1)   # best newcomers first, (B, kmax)
        rank = torch.arange(kmax, device=spikes.device).unsqueeze(0)
        take = (rank < free.unsqueeze(1)) & torch.isfinite(top_v)                   # within the free places, and a real crossing
        admit = torch.zeros_like(spikes).scatter_(1, top_i, take.float())
        self.winners = self.winners | (admit > 0)
        return spikes * self.winners.float()

# Architecture of the entire Diehl and Cook network
# STDP is also performed within this class
class DiehlAndCookNetwork(nn.Module):
    def __init__(self, num_neurons: int = 400):  # NEW: num_neurons (--neurons; was fixed at 400)
        super(DiehlAndCookNetwork, self).__init__()
        
        self.num_neurons: int = num_neurons
        
        self.synapses: nn.Linear = nn.Linear(784, self.num_neurons, bias=False) # connect 784 pixels to each excitatory neuron.
        self.synapses.weight.requires_grad = False # Using STDP instead
        
        # STDP parameters
        self.w_max:    float = 1.0  # weight upper limit
        self.lr_plus:  float = 1e-2 # Learning rate for potentiation 0.01
        self.lr_minus: float = 1e-4 # Learning rate for depression 0.0001
        
        # Trace decay multipliers
        self.decay_x: float = math.exp(-1.0 / 20.0) # Pre-synaptic trace decay
        self.decay_y: float = math.exp(-1.0 / 20.0) # Post-synaptic trace decay
        
        # Initialize weights uniformly between a and b
        nn.init.uniform_(self.synapses.weight, a=0.01, b=0.3)
        with torch.no_grad():
            weight_sum = self.synapses.weight.sum(dim=1, keepdim=True)
            self.synapses.weight.mul_(78.4 / weight_sum)
        
        self.neurons: excitatory_neurons = excitatory_neurons(num_neurons)
        
        # LATERAL INHIBITION USING A 100 x 100 MATRIX
        # A penalty of 200mV
        self.inh_matrix: torch.Tensor = torch.ones(self.num_neurons, self.num_neurons) * 200.0
        # A neuron doesn't inhibit itself
        self.inh_matrix.fill_diagonal_(0.0)
        
        # Track the previous time step's spikes
        self.prev_spikes: torch.Tensor = torch.empty(0)
        
        # Trace memory state storage
        self.x_trace: torch.Tensor = torch.empty(0) # traces of input pixels
        self.y_trace: torch.Tensor = torch.empty(0) # traces of output neurons
        
    def reset(self, batch_size: int, device: torch.device) -> None:
        """Reset the entire network's memory for a new batch. Do not reset the synapses."""
        self.neurons.reset(batch_size, device)
        self.inh_matrix  = self.inh_matrix.to(device)
        self.prev_spikes = torch.zeros(batch_size, self.num_neurons, device=device)
        self.x_trace     = torch.zeros(batch_size, 784, device=device)
        self.y_trace     = torch.zeros(batch_size, self.num_neurons, device=device)
    
    def forward(self, input_spikes: torch.Tensor, learning: bool = True) -> torch.Tensor:
        # input spikes shape: (batch_size, 784)
        # Calculate excitatory current
        x_exc: torch.Tensor = self.synapses(input_spikes)
        
        # Calculate inhibitory current (penalties from the previous timestep)
        # Inhibit the neurons that spiked previously
        x_inh: torch.Tensor = torch.matmul(self.prev_spikes, self.inh_matrix)
        # NEW (--k): winners are never inhibited (by each other); the other neurons only once their image has its k winners.
        # Until then nobody is inhibited, so the next-best neurons can still reach threshold and join.
        if self.neurons.k_winners:
            w = self.neurons.winners
            full = (w.sum(dim=1, keepdim=True) >= self.neurons.k_winners).float()  # type: ignore
            x_inh = x_inh * (~w).float() * full  # type: ignore
        
        # Advance time
        current_spikes: torch.Tensor = self.neurons(x_exc, x_inh, learning=learning)
        
        # STDP
        if learning:
            # Update the traces
            self.x_trace = (self.x_trace * self.decay_x) + input_spikes   # did this pixel fire recently?
            self.y_trace = (self.y_trace * self.decay_y) + current_spikes # did this neuron fire recently?
            
            # When output fired, look back at input trace (potentiation)
            batch_size: int = input_spikes.shape[0]
            post_interaction: torch.Tensor = torch.matmul(current_spikes.t(), self.x_trace) / batch_size
            delta_w_plus: torch.Tensor = (self.lr_plus ) * post_interaction * (self.w_max - self.synapses.weight)
            
            # When input fired, look back at output trace (depression)
            pre_interaction = torch.matmul(self.y_trace.t(), input_spikes) / batch_size
            delta_w_minus = (self.lr_minus ) * pre_interaction * self.synapses.weight
            
            # Apply changes to synapses
            self.synapses.weight.add_(delta_w_plus - delta_w_minus) # delta_w = η(x_pre − x_tar)(w_max − w)^μ
            self.synapses.weight.clamp_(min=0.0, max=self.w_max)
            # BindsNET weight normalization
            weight_sum = self.synapses.weight.sum(dim=1, keepdim=True)
            self.synapses.weight.mul_(78.4 / weight_sum)
            
        self.prev_spikes = current_spikes
        return current_spikes
        
        # current_spikes has shape (batch_size, num_neurons)
        # Row i represents the ith image in our batch
        # Column j represents the jth excitatory neuron
        # current_spikes[i][j] has a value of either 1.0 or 0.0
        # 1.0 indicates neuron j successfully fired at millisecond t (see training and assignment loop) while looking at image i.
        # 0.0 indicates neuron j did not fire when looking at image i.
    
def visualize_learned_templates(model: DiehlAndCookNetwork) -> None:
    print("Extracting weights and thresholds after training...")
    
    # Shape is (400, 784)
    weights: np.ndarray = model.synapses.weight.detach().cpu().numpy()
    
    # Shape becomes (400, 28, 28)
    weight_images: np.ndarray = weights.reshape(model.num_neurons, 28, 28)
    
    # Extract the current adaptive thresholds (theta) for all 400 neurons
    thetas: np.ndarray = model.neurons.theta.detach().cpu().numpy() # type: ignore

    # NEW: above 1,600 neurons one subplot per neuron (6,400 for an 80 x 80 grid) takes matplotlib very long and much memory.
    # There the templates are tiled into ONE image instead (each tile scaled to its own maximum, as imshow scales each subplot),
    # and theta, which no longer fits as a title, is drawn as a second map with one cell per neuron in the same layout.
    if model.num_neurons > 1600:
        side = math.ceil(math.sqrt(model.num_neurons))
        mosaic = np.full((side * 29 + 1, side * 29 + 1), np.nan)          # 28 x 28 tiles with a 1-pixel gap
        for i in range(model.num_neurons):
            r, c = divmod(i, side)
            w = weight_images[i]
            mosaic[1 + r * 29:1 + r * 29 + 28, 1 + c * 29:1 + c * 29 + 28] = w / max(float(w.max()), 1e-12)
        theta_map = np.full(side * side, np.nan)
        theta_map[:model.num_neurons] = thetas - model.neurons.theta_base
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(30, 17), gridspec_kw={"width_ratios": [1.0, 0.6]})
        ax1.imshow(mosaic, cmap='hot', interpolation='nearest')
        ax1.set_axis_off()
        ax1.set_title(f"Synaptic weights of all {model.num_neurons} neurons (row by row; each tile scaled to its own maximum)", fontsize=18)
        im = ax2.imshow(theta_map.reshape(side, side), cmap='viridis', interpolation='nearest')
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_title("θ above -52 mV, same layout (mV)", fontsize=18)
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.02)
        plt.savefig(output_dir / "theta_templates.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        return
    
    # Set up a 20x20 grid for matplotlib
    # Increased figsize and hspace to make room for the text titles
    # NEW: the grid grows with the layer (20 x 20 for 400 neurons, 40 x 40 for 1,600)
    side: int = math.ceil(math.sqrt(model.num_neurons))
    fig, axes = plt.subplots(side, side, figsize=(0.9 * side, 0.9 * side))
    fig.suptitle(f"Synaptic Weights Visualization for ({model.num_neurons} Neurons)", fontsize=20, y=0.95)
    plt.subplots_adjust(wspace=0.05, hspace=0.4) 
    
    # Loop through all neurons and plot their weight image and theta value
    for i, ax in enumerate(axes.flat):
        if i >= model.num_neurons:  # NEW: empty cells after the last neuron
            ax.axis('off')
            continue
        # We use the 'hot' colormap to make high weights look like bright glowing embers
        ax.imshow(weight_images[i], cmap='hot', interpolation='nearest')
        
        # Add the theta value directly above the neuron
        ax.set_title(f"θ: {thetas[i]:.1f}", fontsize=8, pad=2)
        
        # Hide the x and y axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
    plt.savefig(output_dir / f"theta_templates.png")
    plt.close(fig)

def visualize_confusion_matrix(conf_matrix: np.ndarray, step: int) -> None:
    plt.figure(figsize=(8, 6))
    plt.imshow(conf_matrix, interpolation='nearest', cmap='Blues')
    plt.title(f"Confusion Matrix at {step} Samples", fontsize=14)
    plt.colorbar()
    
    tick_marks = np.arange(10)
    plt.xticks(tick_marks, tick_marks) # type: ignore
    plt.yticks(tick_marks, tick_marks) # type: ignore
    plt.ylabel('True Digit Class')
    plt.xlabel('Predicted Digit Class')
    
    # Add the text annotations inside the grid
    thresh = conf_matrix.max() / 2.
    for i in range(10):
        for j in range(10):
            plt.text(j, i, format(conf_matrix[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if conf_matrix[i, j] > thresh else "black")
            
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_{step}.png")
    plt.close()

# ---------------------------------------------------------------------------------------------------------------
# Cooper / BindsNET-style accuracy estimate.
# Port of bindsnet.evaluation.{assign_labels, all_activity, proportion_weighting} and of the bookkeeping in
# bindsnet/examples/mnist/batch_eth_mnist.py. Differences from assign_neuron_labels()/evaluate_network() below:
#   * uses the spikes recorded DURING TRAINING (plasticity on), not a separate no-learning pass
#   * each window of `update_interval` training samples is scored with the assignments computed from the
#     PREVIOUS windows; `rates` accumulate over the whole run (alpha = 1.0), so assignments lag
#   * "all" votes = spikes per class / number of neurons assigned to that class (classes with few assigned
#     neurons are amplified); "proportion" additionally weights each neuron by its class proportion
#   * neurons that have never fired have all-zero rates -> NaN proportions -> set to 0 -> argmax gives class 0,
#     i.e. BindsNET silently assigns every dormant neuron to digit 0 (no "unassigned" state)
#   * the very first window is scored with assignments = -1 everywhere, which is why BindsNET curves start ~10%
# Costs nothing extra: no additional presentations are run.
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def bindsnet_assign_labels(spikes: torch.Tensor, labels: torch.Tensor, n_labels: int, rates: torch.Tensor | None = None, alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # spikes: [n_samples, n_neurons] spike counts (already summed over time); labels: [n_samples]
    n_neurons = spikes.size(1)
    if rates is None:
        rates = torch.zeros((n_neurons, n_labels), device=spikes.device)
    for i in range(n_labels):
        n_labeled = torch.sum(labels == i).float()
        if n_labeled > 0:
            indices = torch.nonzero(labels == i).view(-1)
            rates[:, i] = alpha * rates[:, i] + (torch.sum(spikes[indices], 0) / n_labeled)
    proportions = rates / rates.sum(1, keepdim=True)
    proportions[proportions != proportions] = 0  # NaNs (never-fired neurons) -> 0, exactly as BindsNET does
    assignments = torch.max(proportions, 1)[1]
    return assignments, proportions, rates

@torch.no_grad()
def bindsnet_all_activity(spikes: torch.Tensor, assignments: torch.Tensor, n_labels: int) -> torch.Tensor:
    n_samples = spikes.size(0)
    rates = torch.zeros((n_samples, n_labels), device=spikes.device)
    for i in range(n_labels):
        n_assigns = torch.sum(assignments == i).float()
        if n_assigns > 0:
            indices = torch.nonzero(assignments == i).view(-1)
            rates[:, i] = torch.sum(spikes[:, indices], 1) / n_assigns
    return torch.sort(rates, dim=1, descending=True)[1][:, 0]

@torch.no_grad()
def bindsnet_proportion_weighting(spikes: torch.Tensor, assignments: torch.Tensor, proportions: torch.Tensor, n_labels: int) -> torch.Tensor:
    n_samples = spikes.size(0)
    rates = torch.zeros((n_samples, n_labels), device=spikes.device)
    for i in range(n_labels):
        n_assigns = torch.sum(assignments == i).float()
        if n_assigns > 0:
            indices = torch.nonzero(assignments == i).view(-1)
            rates[:, i] += torch.sum((proportions[:, i] * spikes)[:, indices], 1) / n_assigns
    return torch.sort(rates, dim=1, descending=True)[1][:, 0]

@torch.no_grad()
def assign_neuron_labels(model: DiehlAndCookNetwork, data_loader: DataLoader, device: torch.device, num_steps: int) -> torch.Tensor:
    print("Assigning class labels to neurons")
    model.eval()
    
    # Create a tensor to count spikes: shape [num_neurons neurons, 10 digit classes]
    spike_counts: torch.Tensor = torch.zeros(model.num_neurons, 10, device=device)
    
    for data, targets in data_loader:
        batch_size: int = data.shape[0]
        data, targets = data.to(device), targets.to(device)
        
        # Find the total sum of white pixels for each image in the batch
        # image_sums = data.sum(dim=(1, 2, 3), keepdim=True) + 1e-5
        # Force every image to have the exact same total sum of 75.0
        # data = (data / image_sums) * 75.0
        
        # Generate the 350ms presentation spikes
        spike_data: torch.Tensor = spikegen.rate(data * 0.1, num_steps=num_steps) # type: ignore
        spike_data = spike_data.view(num_steps, batch_size, 784)
        
        model.reset(batch_size, device)
        
        # Track the total spikes fired by each neuron over the 350ms window
        batch_neuron_spikes: torch.Tensor = torch.zeros(batch_size, model.num_neurons, device=device)
        
        # Run the time loop with learning disabled
        for t in range(num_steps):
            out_spikes: torch.Tensor = model(spike_data[t], learning=False) # shape: [batch_size, num_neurons]
            batch_neuron_spikes += out_spikes
            
        # For each image in the batch, map the spikes to its target label
        for digit in range(10):
            # targets has shape (batch_size, )
            mask = (targets == digit)
            if mask.any():
                # Divide by the number of images in the mask to get the average
                spike_counts[:, digit] += batch_neuron_spikes[mask].sum(dim=0) / mask.sum().float()
                  
    # Find which digit caused each neuron to fire the most
    # neuron_assignments[i] will hold the integer digit (0-9) for the i-th neuron
    neuron_assignments: torch.Tensor = torch.argmax(spike_counts, dim=1)
    # Find neurons that fired 0 times
    total_spikes = spike_counts.sum(dim=1)
    dead_neurons = (total_spikes == 0)
    neuron_assignments[dead_neurons] = -1
    
    print("Neuron assignments complete")
    # for digit in range(10):
    #     count = (neuron_assignments == digit).sum().item()
        # print(f"Digit {digit} was assigned to {count} neurons.")
        
    dead_count = (neuron_assignments == -1).sum().item()
    print(f"Unassigned neurons: {dead_count}")
        
    return neuron_assignments

@torch.no_grad()
def evaluate_network(model: DiehlAndCookNetwork, data_loader: DataLoader, neuron_assignments: torch.Tensor, device: torch.device, num_steps: int, return_matrix: bool = False) -> float | tuple[float, np.ndarray]:
    print("Evaluating network accuracy on test set...")
    model.eval()

    correct_predictions: int = 0
    total_predictions:   int = 0
    
    # Initialize a 10x10 confusion matrix
    conf_matrix = torch.zeros(10, 10, dtype=torch.int32, device=device)
    
    # Create a one-hot mapping matrix [num_neurons, 10]
    # This matrix routes spikes from specific neurons into their assigned digit classes.
    assignment_matrix: torch.Tensor = torch.zeros(model.num_neurons, 10, device=device)
    
    # Scatter the 1.0s, ignoring the -1 dead neurons
    valid_mask = (neuron_assignments != -1)
    safe_assignments = torch.where(valid_mask, neuron_assignments, torch.zeros_like(neuron_assignments))
    assignment_matrix.scatter_(1, safe_assignments.unsqueeze(1), 1.0)
    assignment_matrix[~valid_mask] = 0.0 # Erase the temporary zeros used for dead neurons
    
    for data, targets in data_loader:
        batch_size: int = data.shape[0]
        data, targets = data.to(device), targets.to(device)
        
        # Find the total sum of white pixels for each image in the batch
        # image_sums = data.sum(dim=(1, 2, 3), keepdim=True) + 1e-5
        # Force every image to have the exact same total sum of 75.0
        # data = (data / image_sums) * 75.0
        
        spike_data: torch.Tensor = spikegen.rate(data * 0.1, num_steps=num_steps) # type: ignore
        spike_data = spike_data.view(num_steps, batch_size, 784)
        
        model.reset(batch_size, device)
        
        # Track the total spikes fired by each neuron over the 350ms window
        batch_neuron_spikes: torch.Tensor = torch.zeros(batch_size, model.num_neurons, device=device)
        
        for t in range(num_steps):
            out_spikes: torch.Tensor = model(spike_data[t], learning=False)
            batch_neuron_spikes += out_spikes
            
        # Classify all images in the batch
        # Result shape: [batch_size, 10]
        class_votes: torch.Tensor = torch.matmul(batch_neuron_spikes, assignment_matrix)
        
        # The network's final guess is the class with the highest total spikes (evaluated across the whole batch)
        predictions: torch.Tensor = torch.argmax(class_votes, dim=1)
        
        # Populate the confusion matrix
        for true_label, predicted_label in zip(targets, predictions):
            conf_matrix[true_label.long(), predicted_label.long()] += 1
        
        # Count how many predictions match the targets
        correct_predictions += (predictions == targets).sum().item()
        total_predictions += batch_size
    accuracy = (correct_predictions / total_predictions) * 100.0
        
    if return_matrix:
        return accuracy, conf_matrix.cpu().numpy() # type: ignore
    return accuracy

def train(
    model: DiehlAndCookNetwork,
    train_loader: DataLoader,
    snapshot_assign_loader: DataLoader,
    snapshot_eval_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 3,
    num_steps: int = 350,
    track_accuracy_curve: bool = False,
    track_dominant_neuron: bool = True,
    generate_confusion_matrix: bool = False,
    visualize_templates: bool = False,
    snapshot_interval: int = 100,          # NEW: --snapshot-interval (was fixed at 100 below)
    max_batches: int | None = None,        # NEW: --max-batches / --smoke: stop each epoch after this many batches
    window_interval: int = 100,            # NEW: --window-interval: batches per window of the hijacking diagnostics
    hijack_diagnostics: bool = False       # NEW: record them (see below)
) -> DiehlAndCookNetwork:
    
    # Tracking variables for running accuracy
    total_points_processed = 0
    points_history = []
    accuracy_history = []
    snapshot_interval = int(snapshot_interval)  # NEW: now a parameter (default 100, as before)

    # Tracking variables for the Cooper / BindsNET-style running estimate (see bindsnet_* helpers above).
    # BindsNET: update_interval = 250 samples rounded down to whole batches -> 224 samples at batch size 32.
    cooper_batch_size: int = train_loader.batch_size
    cooper_update_steps: int = int(250 / cooper_batch_size)
    cooper_update_interval: int = cooper_update_steps * cooper_batch_size
    cooper_spike_record = torch.zeros(cooper_update_interval, model.num_neurons, device=device)
    cooper_label_record = torch.zeros(cooper_update_interval, dtype=torch.long, device=device)
    cooper_assignments = -torch.ones(model.num_neurons, dtype=torch.long, device=device)
    cooper_proportions = torch.zeros(model.num_neurons, 10, device=device)
    cooper_rates = torch.zeros(model.num_neurons, 10, device=device)
    cooper_points_history = []
    cooper_all_history = []
    cooper_proportion_history = []
    global_batch_idx = 0  # counts batches across epochs (BindsNET restarts `step` every epoch; a global counter avoids a torn window at epoch boundaries)

    # Tracking variables for voltage/theta vs timesteps plot
    dominant_idx = None
    track_steps = []
    track_theta = []
    track_vmax = []
    track_spiked = []

    # NEW: wall-clock time per epoch, for the run's README
    train_start = time.time()
    epoch_seconds: list = []
    unassigned_history: list = []   # NEW: neurons without a label at each snapshot
    shifted_history: list = []      # NEW: accuracy on the snapshot test images shifted by up to --shift px, same labels

    # NEW (hijacking diagnostics: the measurements of accuracy_spike_hypothesis_testing/.../hypo_1). A "window" is
    # window_interval training batches (100 = 3,200 images). At the end of each window: every neuron's spikes during it
    # (learning on), its template sharpness (share of its weight on its 100 largest weights: ~0.23 for a fresh random row,
    # 0.5-0.8 for a digit) and theta; the number of untrained neurons (sharpness < 0.35); and the hijacker index (share of
    # the window's weight change carried by the 20 neurons that changed most). A neuron is "recruited" at the first window
    # end where its sharpness reaches 0.35. Ten times per window the whole weight matrix is also kept (float16, on the CPU),
    # so that for a few "hijacker windows" (the window's most active neuron was recruited in it and took at least 10x a fair
    # share of its spikes) the 8 most active neurons' weights can be shown at 11 points through the window. One such window
    # is kept after 5 %, 30 % and 60 % of training. Saved to hijack.npz; the figures are drawn after training (save_hijack).
    if hijack_diagnostics:
        n_neur: int = model.num_neurons
        win_spikes = torch.zeros(n_neur, device=device)          # spikes in the current window
        sub_spikes = torch.zeros(n_neur, device=device)          # spikes since the last sub-point
        W_prev = model.synapses.weight.detach().clone()          # weights at the previous window end
        recruit_step = np.full(n_neur, np.nan)                   # images seen when each neuron was recruited (NaN = not yet)
        sub_every: int = max(1, window_interval // 10)           # 10 sub-points per window
        sub_W: list = [W_prev.half().cpu()]                      # weights at each sub-point, the window's start first
        sub_S: list = []                                         # spikes in each stretch between sub-points
        sub_P: list = [0]                                        # images seen at each sub-point
        n_batches_epoch = len(train_loader) if max_batches is None else min(len(train_loader), max_batches)
        total_images = num_epochs * n_batches_epoch * train_loader.batch_size
        watch: list = [int(f * total_images) for f in (0.05, 0.3, 0.6)]   # keep one hijacker window after each of these
        hw_list: list = []                                       # the hijacker windows kept
        hw_best: dict | None = None                              # the clearest one seen (shown if none came after a watch point)
        win_P, win_S, win_sharp, win_theta, win_reservoir, win_hijack, win_active = [], [], [], [], [], [], []


    for epoch in range(num_epochs):
        for batch_idx, (data, targets) in enumerate(train_loader):
            if max_batches is not None and batch_idx >= max_batches:  # NEW (--max-batches, --smoke): end the epoch early
                break
            batch_size: int = data.shape[0]
            data, targets = data.to(device), targets.to(device)
            
            # Find the total sum of white pixels for each image in the batch
            # image_sums = data.sum(dim=(1, 2, 3), keepdim=True) + 1e-5
            # Force every image to have the exact same total sum of 75.0
            # data = (data / image_sums) * 75.0
            
            # Generate poisson spike trains.
            spike_data: torch.Tensor = spikegen.rate(data * 0.1, num_steps=num_steps) # type: ignore
            # Flatten spatial dimensions: shape becomes [num_steps, batch_size, 784]
            spike_data = spike_data.view(num_steps, batch_size, 784)

            # Reset the network memory for a new batch
            model.reset(batch_size, device)

            # Spike counts of this batch over the whole presentation (plasticity on) for the Cooper / BindsNET-style estimate
            batch_train_spikes = torch.zeros(batch_size, model.num_neurons, device=device)
            
            # Identify the greediest neuron after 5,000 samples
            if track_dominant_neuron and dominant_idx is None and total_points_processed > 5000:
                dominant_idx = torch.argmin(model.neurons.theta).item() # type: ignore
                print(f"\n Tracking passive neuron #{dominant_idx}")
            
            # Track the highest voltage it reaches in this batch.
            highest_v_in_batch = torch.full((), -1000.0, device=device)
            dominant_spike_count = torch.zeros((), device=device)

            for t in range(num_steps):
                out_spikes: torch.Tensor = model(spike_data[t])
                batch_train_spikes += out_spikes
                if track_dominant_neuron and dominant_idx is not None:
                    highest_v_in_batch = torch.maximum(highest_v_in_batch, model.neurons.raw_v[:, dominant_idx].max())
                    dominant_spike_count += out_spikes[:, dominant_idx].sum()

            total_points_processed += batch_size

            # Cooper / BindsNET-style estimate: fill the window; every cooper_update_steps batches score it with the
            # assignments from the previous windows, then update the (cumulative) assignments. Two .item() calls per window.
            if track_accuracy_curve and batch_size == cooper_batch_size:
                slot = (global_batch_idx % cooper_update_steps) * cooper_batch_size
                cooper_spike_record[slot:slot + batch_size] = batch_train_spikes
                cooper_label_record[slot:slot + batch_size] = targets
                if (global_batch_idx + 1) % cooper_update_steps == 0:
                    all_pred = bindsnet_all_activity(cooper_spike_record, cooper_assignments, 10)
                    prop_pred = bindsnet_proportion_weighting(cooper_spike_record, cooper_assignments, cooper_proportions, 10)
                    cooper_points_history.append(total_points_processed)
                    cooper_all_history.append(100.0 * (all_pred == cooper_label_record).float().mean().item())
                    cooper_proportion_history.append(100.0 * (prop_pred == cooper_label_record).float().mean().item())
                    cooper_assignments, cooper_proportions, cooper_rates = bindsnet_assign_labels(cooper_spike_record, cooper_label_record, 10, cooper_rates)
            global_batch_idx += 1
            # NEW: hijacking diagnostics (see the start of train())
            if hijack_diagnostics:
                bsum = batch_train_spikes.sum(dim=0)
                win_spikes += bsum
                sub_spikes += bsum
                end_of_window: bool = (global_batch_idx % window_interval == 0)
                if global_batch_idx % sub_every == 0 or end_of_window:
                    sub_W.append(model.synapses.weight.detach().half().cpu())
                    sub_S.append(sub_spikes.cpu().numpy().copy())
                    sub_P.append(total_points_processed)
                    sub_spikes.zero_()
                if end_of_window:
                    with torch.no_grad():
                        W = model.synapses.weight.detach()
                        sharp = (torch.topk(W, min(100, W.shape[1]), dim=1).values.sum(dim=1) / W.sum(dim=1)).float().cpu().numpy()
                        dw = torch.linalg.norm((W - W_prev).float(), dim=1)        # how far each neuron's weights moved in the window
                        dw_total = float(dw.sum())
                        hij = float(torch.topk(dw, min(20, n_neur)).values.sum()) / dw_total if dw_total > 0 else float("nan")
                        W_prev = W.clone()
                    ws = win_spikes.cpu().numpy().copy()
                    win_spikes.zero_()
                    th = (model.neurons.theta.detach().float().cpu().numpy() - model.neurons.theta_base).copy()  # type: ignore
                    newly = (sharp >= 0.35) & np.isnan(recruit_step)
                    recruit_step[newly] = total_points_processed
                    win_P.append(total_points_processed); win_S.append(ws.astype(np.float32)); win_sharp.append(sharp.astype(np.float16))
                    win_theta.append(th.astype(np.float32)); win_reservoir.append(int((sharp < 0.35).sum()))
                    win_hijack.append(hij); win_active.append(int((ws > 0).sum()))
                    top = int(ws.argmax())
                    share = float(ws[top] / max(float(ws.sum()), 1.0))
                    if ws.sum() > 0 and newly[top] and share >= 10.0 / n_neur:   # a hijacker window
                        idx = np.argsort(-ws, kind="stable")[:8]                 # its 8 most active neurons
                        ti = torch.as_tensor(idx)
                        cand = dict(start=sub_P[0], end=total_points_processed, neurons=idx, share=ws[idx] / ws.sum(),
                                    recruit=recruit_step[idx].copy(), theta=th[idx], sharp=sharp[idx], top_share=share,
                                    weights=np.stack([w[ti].numpy() for w in sub_W]),            # (sub-points, 8, 784) float16
                                    sub_points=np.array(sub_P), sub_spikes=np.stack(sub_S)[:, idx])   # (stretches, 8)
                        if watch and total_points_processed >= watch[0]:
                            hw_list.append(cand)
                            while watch and total_points_processed >= watch[0]:
                                watch.pop(0)
                        if hw_best is None or share > hw_best["top_share"]:
                            hw_best = cand
                    sub_W = [model.synapses.weight.detach().half().cpu()]
                    sub_S = []
                    sub_P = [total_points_processed]

            if track_dominant_neuron and dominant_idx is not None:
                track_steps.append(total_points_processed)
                track_vmax.append(highest_v_in_batch.item())
                track_theta.append(model.neurons.theta[dominant_idx].item())
                track_spiked.append(dominant_spike_count.item() > 0)
            
            # Estimated accuracy evaluation
            if track_accuracy_curve and batch_idx % snapshot_interval == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Estimating current accuracy...")
                temp_labels = assign_neuron_labels(model, snapshot_assign_loader, device, num_steps)
                snapshot_acc = evaluate_network(model, snapshot_eval_loader, temp_labels, device, num_steps, return_matrix=False)
                print(snapshot_acc)
                points_history.append(total_points_processed)
                accuracy_history.append(snapshot_acc)
                unassigned_history.append(int((temp_labels == -1).sum().item()))  # NEW: neurons with no label at this snapshot
                if snapshot_shifted_loader is not None:   # NEW: the same test images shifted by up to --shift px, same labels
                    shifted_history.append(float(evaluate_network(model, snapshot_shifted_loader, temp_labels, device, num_steps, return_matrix=False)))
        
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} processed.")
        epoch_seconds.append(time.time() - train_start - sum(epoch_seconds))  # NEW
        print(f"Epoch {epoch+1} finished in {epoch_seconds[-1] / 60:.1f} min")      # NEW
    print("Training complete")

    # Plot accuracy curve
    if track_accuracy_curve and len(points_history) > 0:
        # Tag outputs with the run's key parameters and a timestamp so successive runs never overwrite each other
        run_tag = (f"inh{model.inh_matrix[0, 1].item():g}_tp{model.neurons.theta_plus:g}"
                   f"_td{-1.0 / math.log(model.neurons.theta_decay):.0e}_{time.strftime('%Y%m%d-%H%M%S')}")
        plt.figure(figsize=(10, 6))
        plt.plot(cooper_points_history, cooper_all_history, linestyle='-', color='tab:gray', linewidth=1, alpha=0.8, label=f'BindsNET "all" (training window of {cooper_update_interval})')
        plt.plot(cooper_points_history, cooper_proportion_history, linestyle='-', color='tab:orange', linewidth=1, alpha=0.8, label=f'BindsNET "proportion" (training window of {cooper_update_interval})')
        plt.plot(points_history, accuracy_history, linestyle='-', color='blue', linewidth=2, label=f'Held-out (assign on {len(snapshot_assign_loader.dataset):,} train, score {len(snapshot_eval_loader.dataset):,} test)')  # NEW: the actual sizes (were fixed at 2k / 1k)
        if shifted_history:   # NEW: the same snapshots on the shifted test images
            plt.plot(points_history, shifted_history, linestyle='-', color='tab:cyan', linewidth=1.5, label=f'Held-out, shifted by up to ±{ARGS.shift} px')
        plt.title(f"Accuracy Curve ({model.num_neurons} Neurons) | {run_tag}", fontsize=11)
        plt.xlabel("Number of Training Points Processed")
        plt.ylabel("Accuracy (%)")
        plt.ylim(0, 100)  # NEW: fixed 0-100 axis, as for every accuracy plot in this project
        plt.legend(loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.7)
        # Raw numbers behind the plot, so curves can be re-plotted / overlaid without re-running
        np.savez(output_dir / f"accuracy-time_{run_tag}.npz",
                 points=np.array(points_history), accuracy=np.array(accuracy_history),
                 cooper_points=np.array(cooper_points_history), cooper_all=np.array(cooper_all_history), cooper_proportion=np.array(cooper_proportion_history))
        plt.savefig(output_dir / f"accuracy-time_{run_tag}.png")
        plt.close()

    # Plot the neuron voltage-theta/time graph
    if track_dominant_neuron and dominant_idx is not None and len(track_steps) > 1:
        print(f"Plotting voltage plot for passive neuron #{dominant_idx}...")
        plt.figure(figsize=(12, 6))
        plt.plot(track_steps, track_vmax, color='blue', label='Max Voltage ($V_{max}$)', linewidth=2)
        points = np.array([track_steps, track_theta]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        segment_colors = ['red' if spiked else 'green' for spiked in track_spiked[1:]]
        lc = LineCollection(segments, colors=segment_colors, linewidth=2) # type: ignore
        plt.gca().add_collection(lc)

        plt.title(f"Passive Neuron #{dominant_idx} Voltage-Theta/Time Graph", fontsize=16)
        plt.xlabel("Number of Training Points Processed", fontsize=12)
        plt.ylabel("Voltage (mV)", fontsize=12)
        plt.axvspan(115000, 130000, color='gray', alpha=0.2, label='Observed Accuracy Spike Window')

        legend_elements = [
            Line2D([0], [0], color='blue', lw=2, label='Max Voltage ($V_{max}$)'),
            Line2D([0], [0], color='red', lw=2, label='Threshold ($\ttheta$) - Spiking'),
            Line2D([0], [0], color='green', lw=2, label='Threshold ($\ttheta$) - Not Spiking'),
            plt.Rectangle((0, 0), 1, 1, fc='gray', alpha=0.2, label='Observed Accuracy Spike Window') # type: ignore
        ]
        plt.legend(handles=legend_elements, fontsize=12, loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(output_dir / f"neuron_{dominant_idx}_intersection.png", dpi=300)
        plt.close()
    
    if generate_confusion_matrix:
        temp_labels = assign_neuron_labels(model, snapshot_assign_loader, device, num_steps)
        _, c_matrix = evaluate_network(model, snapshot_eval_loader, temp_labels, device, num_steps, return_matrix=True) # type: ignore
        visualize_confusion_matrix(c_matrix, total_points_processed)
    
    if visualize_templates:
        visualize_learned_templates(model)
        
    # neuron_labels = assign_neuron_labels(model, train_loader, device, num_steps)
    # test_accuracy = evaluate_network(model, test_loader, neuron_labels, device, num_steps)
    # print(f"Final test set accuracy: {test_accuracy}%")
    
    # NEW: the curves and timings, for run.json and the run's README
    HISTORY.update(points=points_history, accuracy=accuracy_history, cooper_points=cooper_points_history,
                   cooper_all=cooper_all_history, cooper_proportion=cooper_proportion_history,
                   cooper_update_interval=cooper_update_interval, epoch_seconds=epoch_seconds,
                   images_seen=total_points_processed, unassigned=unassigned_history, shifted=shifted_history)
    if hijack_diagnostics:
        if not hw_list and hw_best is not None:   # no hijacker window after the watch points: show the clearest one seen
            hw_list = [hw_best]
        HIJACK.update(points=np.array(win_P), spikes=np.array(win_S), sharp=np.array(win_sharp), theta=np.array(win_theta),
                      reservoir=np.array(win_reservoir), index=np.array(win_hijack), active=np.array(win_active),
                      recruit=recruit_step, windows=hw_list, window_images=window_interval * train_loader.batch_size)

    return model


# ---------------------------------------------------------------------------------------------------------------
# NEW (2026-12-27): the hijacking diagnostics' figures (as in accuracy_spike_hypothesis_testing/.../hypo_1_plots.py)
# ---------------------------------------------------------------------------------------------------------------
def _twin_accuracy(ax) -> None:
    """Held-out accuracy (snapshots) on a second y-axis, fixed at 0-100."""
    if HISTORY.get("points"):
        ax2 = ax.twinx()
        ax2.plot(HISTORY["points"], HISTORY["accuracy"], color="blue", alpha=0.35, linewidth=1.5, label="held-out accuracy (snapshots)")
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("Accuracy (%)", color="blue")

def save_hijack(run_dir: Path, model: DiehlAndCookNetwork, final: dict | None) -> dict:
    """Writes hijack.npz and the five figures; returns a summary for run.json and the README."""
    hj = HIJACK
    pts = np.asarray(hj["points"], dtype=float)
    N = model.num_neurons
    rec = hj["recruit"]
    wimg = hj["window_images"]
    arrays = {k: hj[k] for k in ("points", "spikes", "sharp", "theta", "reservoir", "index", "active", "recruit")}
    for i, w in enumerate(hj["windows"], 1):
        for k, v in w.items():
            arrays[f"window{i}_{k}"] = np.asarray(v)
    np.savez_compressed(run_dir / "hijack.npz", **arrays)
    summary = {"windows": int(len(pts)), "window_images": int(wimg), "recruited": int((~np.isnan(rec)).sum()),
               "untrained_end": int(hj["reservoir"][-1]) if len(pts) else N,
               "index_median": float(np.nanmedian(hj["index"])) if len(pts) else float("nan"),
               "index_last": float(hj["index"][-1]) if len(pts) else float("nan"),
               "hijack_windows": [{"start": int(w["start"]), "end": int(w["end"]), "top_neuron": int(w["neurons"][0]),
                                   "top_share": float(w["top_share"])} for w in hj["windows"]]}
    if len(pts) == 0:
        return summary
    foot = f"{run_dir.name}"
    ws = hj["spikes"]

    # 1. Window activity by recruitment order. Rows: neurons sorted by recruitment time (never recruited at the bottom);
    #    columns: windows; colour: sqrt of the neuron's share of the window's spikes. A recruit that hijacks shows as a bright
    #    block starting at its cyan dot. Lime triangles: the windows drawn in hijack_window_*.png.
    share = ws / np.maximum(ws.sum(1, keepdims=True), 1e-9)
    order = np.argsort(np.where(np.isnan(rec), np.inf, rec), kind="stable")
    fig, ax = plt.subplots(figsize=(12, 11 if N > 800 else 7))
    spacing = pts[1] - pts[0] if len(pts) > 1 else pts[0]
    im = ax.imshow(np.sqrt(share[:, order].T), aspect="auto", cmap="magma", interpolation="nearest",
                   extent=[pts[0] - spacing, pts[-1], N - 0.5, -0.5])
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("sqrt(share of window spikes)")
    rows = np.arange(N); rs = rec[order]; ok = ~np.isnan(rs)
    ax.scatter(rs[ok], rows[ok], s=3, color="cyan", label="recruitment time of this neuron")
    row_of = {int(n): r for r, n in enumerate(order)}
    for i, w in enumerate(hj["windows"], 1):
        r = row_of[int(w["neurons"][0])]
        ax.scatter([w["end"]], [r], s=70, marker=">", color="lime", edgecolors="black", linewidths=0.5, zorder=5,
                   label="hijacker windows drawn in hijack_window_*.png" if i == 1 else None)
        ax.annotate(str(i), (w["end"], r), xytext=(7, 0), textcoords="offset points", color="lime", fontsize=10, va="center")
    ax.set_xlabel("Number of training images")
    ax.set_ylabel("Neurons, sorted by recruitment time (never recruited at the bottom)")
    ax.set_title(f"Window activity by recruitment order (windows of {wimg:,} images)", loc="left", fontweight="bold")
    ax.legend(loc="lower left", fontsize=8)
    fig.text(0.01, 0.005, foot, fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(run_dir / "activity_by_recruitment.png", dpi=150); plt.close(fig)

    # 2. Each hijacker window: its 8 most active neurons (rows) at 11 points through the window (columns). Each tile is the
    #    neuron's 784 weights as a 28 x 28 image, on one colour scale per row; its title gives the neuron's spikes in the
    #    stretch before it. The row label gives the neuron's share of the window's spikes, when it was recruited, its
    #    sharpness and its threshold rise at the window's end.
    for i, w in enumerate(hj["windows"], 1):
        Wt = np.asarray(w["weights"], dtype=np.float32)          # (P, R, 784)
        P, R = Wt.shape[0], Wt.shape[1]
        fig, axes = plt.subplots(R, P, figsize=(1.3 * P + 2.6, 1.45 * R + 1.2), squeeze=False)
        for r in range(R):
            vmax = float(Wt[:, r].max())
            for c in range(P):
                ax = axes[r, c]
                ax.imshow(Wt[c, r].reshape(28, 28), cmap="hot", vmin=0.0, vmax=vmax, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                head = (f"{int(w['sub_points'][c]):,}\n" if r == 0 else "")
                ax.set_title(head + ("start" if c == 0 else f"{int(w['sub_spikes'][c - 1, r])} sp"), fontsize=7, pad=2)
            rc = w["recruit"][r]
            when = ("recruited in this window" if rc == w["end"] else "not recruited" if np.isnan(rc) else f"recruited at {rc / 1000:.0f}k")
            axes[r, 0].set_ylabel(f"neuron {int(w['neurons'][r])}\n{100 * w['share'][r]:.1f} % of spikes\n{when}\n"
                                  f"sharpness {float(w['sharp'][r]):.2f}, θ +{float(w['theta'][r]):.2f}",
                                  fontsize=7, rotation=0, ha="right", va="center", labelpad=6)
        fig.suptitle(f"Hijacker window {i}: training images {int(w['start']):,}–{int(w['end']):,}. Rows: its 8 most active neurons; "
                     f"columns: their weights at {P} points through the window\n(column heads: training images seen; tile titles: "
                     "the neuron's spikes since the previous column)", fontsize=10, x=0.01, ha="left")
        fig.text(0.01, 0.005, foot, fontsize=7, color="gray")
        fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(run_dir / f"hijack_window_{i}.png", dpi=110); plt.close(fig)

    # 3. Neuron counts: untrained (template still random), fired during the window, unassigned at each snapshot and at the end.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(pts, hj["reservoir"], color="black", linewidth=2, label="untrained: template still random (top-100 share < 0.35)")
    ax.plot(pts, hj["active"], color="tab:green", linewidth=1.2, label="fired at least once in the window (training, learning on)")
    if HISTORY.get("unassigned"):
        ax.plot(HISTORY["points"], HISTORY["unassigned"], color="tab:red", linewidth=1.5, marker="o", markersize=3,
                label=f"unassigned at snapshots (no spike on {ARGS.assign_images:,} labelling images)")
    if final:
        ax.scatter([pts[-1]], [final["unassigned_neurons"]], marker="*", s=180, color="darkred", zorder=5,
                   label=f"unassigned at the end: {final['unassigned_neurons']:,} (labels from {final['assign_images']:,} images)")
    ax.set_ylim(0, N * 1.02); ax.set_xlabel("Number of training images"); ax.set_ylabel(f"Neurons (of {N:,})")
    ax.grid(True, linestyle="--", alpha=0.5); ax.legend(loc="best", fontsize=8, framealpha=0.85)
    ax.set_title("Untrained, active and unassigned neurons", loc="left", fontweight="bold")
    fig.text(0.01, 0.005, foot, fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(run_dir / "neuron_counts.png", dpi=150); plt.close(fig)

    # 4. Hijacker index: share of the window's weight change carried by the 20 neurons that changed most.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(pts, hj["index"], color="purple", linewidth=2, label="share of the window's weight change carried by the 20 biggest movers")
    ax.axhline(min(20, N) / N, color="gray", linestyle="--", linewidth=0.8, label=f"if every neuron changed equally ({min(20, N) / N:.3f})")
    ax.set_ylim(0, 1); ax.set_xlabel("Number of training images"); ax.set_ylabel("Hijacker index")
    ax.grid(True, linestyle="--", alpha=0.5); ax.legend(loc="upper right", fontsize=8)
    _twin_accuracy(ax)
    ax.set_title("Hijacker index", loc="left", fontweight="bold")
    fig.text(0.01, 0.005, foot, fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(run_dir / "hijacker_index.png", dpi=150); plt.close(fig)

    # 5. Winner age: age (images since recruitment) of each window's 5 most active neurons, and where its spikes come from.
    S = len(pts)
    med_age = np.full(S, np.nan); min_age = np.full(S, np.nan); young = np.full(S, np.nan); untrained = np.full(S, np.nan)
    for t in range(S):
        wv = ws[t]; tot = wv.sum()
        if tot <= 0:
            continue
        known = np.where(rec <= pts[t], rec, np.nan)                 # recruitment times as known at this window's end
        age = pts[t] - known
        top5 = np.argsort(-wv, kind="stable")[:5]
        if np.any(~np.isnan(age[top5])):
            med_age[t] = np.nanmedian(age[top5]); min_age[t] = np.nanmin(age[top5])
        young[t] = 100.0 * wv[(~np.isnan(age)) & (age < 10_000)].sum() / tot
        untrained[t] = 100.0 * wv[np.isnan(age)].sum() / tot
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax.plot(pts, med_age / 1000, color="darkred", linewidth=2, label="median age of the window's 5 most active neurons")
    ax.plot(pts, min_age / 1000, color="salmon", linewidth=1.2, label="youngest of the five")
    ax.axhline(10, color="gray", linewidth=0.8, linestyle="--", label='"young" = recruited < 10k images ago')
    ax.set_ylabel("Age (k images since recruitment)"); ax.grid(True, linestyle="--", alpha=0.5); ax.legend(loc="upper left", fontsize=8)
    _twin_accuracy(ax)
    ax.set_title("Age of the five most active neurons in each window", loc="left", fontweight="bold")
    bx.plot(pts, young, color="darkorange", linewidth=2, label="% of window spikes from neurons recruited < 10k images ago")
    bx.plot(pts, untrained, color="gray", linewidth=1.5, label="% of window spikes from untrained neurons")
    bx.set_ylim(0, 100); bx.set_ylabel("% of the window's spikes"); bx.set_xlabel("Number of training images")
    bx.grid(True, linestyle="--", alpha=0.5); bx.legend(loc="upper right", fontsize=8)
    bx.set_title("Where each window's spikes come from", loc="left", fontweight="bold")
    fig.text(0.01, 0.005, foot, fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(run_dir / "winner_age.png", dpi=150); plt.close(fig)
    return summary

# ---------------------------------------------------------------------------------------------------------------
# NEW (2026-12-27): the final test, and saving each run (run.json, model.npz and a README.md listing its settings)
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def final_test(model: DiehlAndCookNetwork, device: torch.device, num_steps: int, n_assign: int, n_test: int) -> tuple[dict, np.ndarray]:
    """Diehl & Cook's way of scoring the trained network: learning off and thresholds fixed, each neuron labelled with the
    digit it responds to most over n_assign training images (they used one pass over the whole training set), then each of
    n_test test images classified by the summed spikes of each label's neurons. The snapshots during training label from
    --assign-images training images (2,000 by default), which leaves many neurons of a large layer without a label, and score
    --eval-images test images (1,000 by default: about +-1 point)."""
    print(f"Final test: labels from {n_assign} training images, accuracy on {n_test} test images")
    assign_loader = DataLoader(torch.utils.data.Subset(train_dataset, range(0, n_assign)), batch_size=512, shuffle=False)
    full_test_loader = DataLoader(torch.utils.data.Subset(test_dataset, range(0, n_test)), batch_size=512, shuffle=False)
    labels = assign_neuron_labels(model, assign_loader, device, num_steps)
    acc, conf = evaluate_network(model, full_test_loader, labels, device, num_steps, return_matrix=True)  # type: ignore
    acc_s, conf_s = float("nan"), None
    if ARGS.shift > 0:   # NEW: the same test images shifted by up to --shift px, scored with the same labels
        shifted_loader = DataLoader(shifted_test_set(n_test, ARGS.shift), batch_size=512, shuffle=False)
        acc_s, conf_s = evaluate_network(model, shifted_loader, labels, device, num_steps, return_matrix=True)  # type: ignore
    visualize_confusion_matrix(conf, HISTORY.get("images_seen", 0))
    lab = labels.cpu().numpy()
    p = acc / 100.0
    print(f"Final test accuracy: {acc:.2f}% on {n_test} test images (shifted ±{ARGS.shift} px: {acc_s:.2f}%) | unassigned neurons at the end: {int((lab < 0).sum())} of {len(lab)}")
    return ({"accuracy": float(acc), "assign_images": n_assign, "test_images": n_test,
             "standard_error": float(100.0 * math.sqrt(max(p * (1.0 - p), 0.0) / max(n_test, 1))),
             "labelled_neurons": int((lab >= 0).sum()), "unassigned_neurons": int((lab < 0).sum()), "neurons_per_class": [int((lab == c).sum()) for c in range(10)],
             "per_class_accuracy": [float(100.0 * conf[c, c] / max(conf[c].sum(), 1)) for c in range(10)],
             "accuracy_shifted": float(acc_s), "shift": ARGS.shift,
             "per_class_accuracy_shifted": [float(100.0 * conf_s[c, c] / max(conf_s[c].sum(), 1)) for c in range(10)] if conf_s is not None else None,
             "confusion_shifted": conf_s.tolist() if conf_s is not None else None,
             "confusion": conf.tolist()}, lab)

def _settings(model: DiehlAndCookNetwork) -> dict:
    """The network's constants, read from the model itself, so the README stays right if they are changed in the code."""
    n = model.neurons
    tau_steps = -1.0 / math.log(n.theta_decay) if n.theta_decay < 1.0 else float("inf")
    return {"neurons": model.num_neurons, "inputs": model.synapses.in_features,
            "inhibition_mV": float(model.inh_matrix[0, 1].item()) if model.num_neurons > 1 else 0.0,
            "theta_plus": n.theta_plus, "theta_step_mV": n.theta_plus / 16, "theta_tau_steps": tau_steps,
            "theta_tau_images": tau_steps * train_loader.batch_size / 350,        # one step = 1 ms of a whole batch
            "theta_base_mV": n.theta_base, "E_rest_mV": n.E_rest, "tau_m_ms": -1.0 / math.log(n.decay),
            "w_max": model.w_max, "row_sum": float(model.synapses.weight.sum(dim=1).mean().item()),
            "lr_plus": model.lr_plus, "lr_minus": model.lr_minus, "trace_tau_ms": -1.0 / math.log(model.decay_x),
            "batch_size": train_loader.batch_size, "steps_per_image": 350, "input_rate": 0.1, "k": n.k_winners}

def _hardware(device: torch.device) -> str:
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type.upper()
    job = os.environ.get("SLURM_JOB_NAME")
    return f"Unity job `{job}` on {platform.node()} ({gpu})" if job else f"local run ({gpu})"

def write_run_readme(run_dir: Path, info: dict) -> None:
    """README.md for one run: what it was started with, every setting that shapes the result, and the numbers."""
    s, a, h, f = info["settings"], info["args"], info["history"], info["final_test"]
    ipe = h.get("images_seen", 0) / max(a["epochs"], 1)                       # images per epoch (60,000 unless --max-batches)
    def by_epoch(points, values):
        pts, val = np.asarray(points, dtype=float), np.asarray(values, dtype=float)
        ep = np.ceil(pts / max(ipe, 1)).astype(int)                           # 1-based epoch of each point
        return ep, val
    L = [f"<!-- written by {Path(__file__).name} at the end of the run -->",
         f"# {info['run_name']}\n",
         f"single-layer Diehl & Cook network · MNIST · {s['neurons']:,} neurons · {a['epochs']} epoch{'s' if a['epochs'] != 1 else ''} × {int(ipe):,} images · "
         f"seed {a['seed'] if a['seed'] is not None else 'none'} · {info['hardware']}, {info['minutes']:.0f} min\n"]
    if a["smoke"]:
        L.append("**Smoke test: a few batches on tiny settings, to check that the code runs. Its numbers mean nothing.**\n")
    L.append("**Started with** (every setting not on this line is the default):\n```\n" + info["command"] + "\n```\n")
    L.append("## Settings\n\n| | |\n|---|---|")
    rows = [
        ("neurons", f"{s['neurons']:,} excitatory neurons, each connected to all {s['inputs']} pixels"),
        ("competition", (f"k = {s['k']}: the first {s['k']} neurons to reach threshold share each image (no inhibition among them, "
                         f"none at all until there are {s['k']}; same-ms ties go to the higher potential); every other neuron is then "
                         f"silenced ({s['inhibition_mV']:g} mV per winner spike, and its crossings are dropped)") if s.get("k") else
                        (f"lateral inhibition: each spike subtracts {s['inhibition_mV']:g} mV from every other neuron on the next ms; "
                         "no tie-break (neurons that cross threshold in the same ms all fire)")),
        ("adaptive threshold", f"threshold = {s['theta_base_mV']:g} mV + θ; θ rises θ+/16 = {s['theta_step_mV']:g} mV per spike "
                               f"(θ+ = {s['theta_plus']:g}) and decays back with τ = {s['theta_tau_steps']:.3g} steps ≈ "
                               f"{s['theta_tau_images']:,.0f} training images (one step = 1 ms of a whole batch of {s['batch_size']}; "
                               "Diehl & Cook: τ = 1e7 ms ≈ 20,000 images)"),
        ("weights", f"initial uniform 0.01–0.3; every neuron's weights rescaled to sum {s['row_sum']:.1f} (mean "
                    f"{s['row_sum'] / s['inputs']:.3f}) at the start and after every STDP update; w_max {s['w_max']:g}"),
        ("STDP", f"on a neuron's spike: + lr+ × input trace × (w_max − w); on an input spike: − lr− × neuron trace × w; "
                 f"lr+ {s['lr_plus']:g}, lr− {s['lr_minus']:g}; traces τ {s['trace_tau_ms']:.0f} ms"),
        ("training", f"{a['epochs']} epoch{'s' if a['epochs'] != 1 else ''}, batches of {s['batch_size']} images run in parallel (one set of weights; updates averaged over the batch)"),
        ("scoring during training", f"every {a['snapshot_interval']} batches ({a['snapshot_interval'] * s['batch_size']:,} images): learning off, "
                                    f"neurons labelled from training images 0–{a['assign_images'] - 1:,}, accuracy on test images 0–{a['eval_images'] - 1:,}"
                                    + (f" and on the same images shifted by up to ±{a.get('shift', 2)} px" if a.get("shift") else "")),
        ("final test", (f"learning off: neurons labelled from training images 0–{f['assign_images'] - 1:,}, accuracy on test images "
                        f"0–{f['test_images'] - 1:,}" + (f" and on the same images shifted by up to ±{f['shift']} px" if f.get("shift") else "")) if f else "not run (`--final-test` not given)"),
    ]
    L += [f"| {k} | {v} |" for k, v in rows]
    L.append(f"\nFixed in the code for every run: leaky integrate-and-fire neurons (rest and reset {s['E_rest_mV']:g} mV, τ_m "
             f"{s['tau_m_ms']:.0f} ms, no refractory period); pixels → Poisson spikes with probability {s['input_rate']:g} × intensity "
             f"per ms (at most {1000 * s['input_rate']:.0f} Hz), {s['steps_per_image']} ms per image, no rest between images, no input "
             "normalisation. A neuron's label is the digit it fires most for on average; a test image is classified as the label whose "
             "neurons fire the most spikes in total.\n")
    L.append("## Results\n")
    if f:
        L.append(f"- **Final test: {f['accuracy']:.2f} % on {f['test_images']:,} test images" + (f", {f['accuracy_shifted']:.2f} % on the same images shifted by up to ±{f['shift']} px" if f.get("accuracy_shifted") == f.get("accuracy_shifted") and f.get("accuracy_shifted") is not None else "") + f"** (± {f['standard_error']:.2f} standard error); "
                 f"labels from {f['assign_images']:,} training images, on which {f['labelled_neurons']:,} of {s['neurons']:,} neurons fired")
        L.append("- Per digit (%): " + " · ".join(f"{c}: {x:.1f}" for c, x in enumerate(f["per_class_accuracy"])))
        if f.get("per_class_accuracy_shifted"):
            L.append("- Per digit, shifted (%): " + " · ".join(f"{c}: {x:.1f}" for c, x in enumerate(f["per_class_accuracy_shifted"])))
        L.append("- Neurons per label: " + " · ".join(f"{c}: {n}" for c, n in enumerate(f["neurons_per_class"])))
    if h.get("accuracy"):
        ep, acc = by_epoch(h["points"], h["accuracy"])
        last3 = acc[ep > a["epochs"] - 3]
        per_ep = [acc[ep == e].mean() for e in range(1, a["epochs"] + 1) if (ep == e).any()]
        L.append(f"- Snapshots during training ({a['assign_images']:,} labelling / {a['eval_images']:,} test images): mean of the last "
                 f"3 epochs {last3.mean():.1f} %, best {acc.max():.1f} %, last {acc[-1]:.1f} %"
                 + (f"; shifted ±{a.get('shift', 2)} px: mean of the last 3 epochs {np.asarray(h['shifted'])[ep > a['epochs'] - 3].mean():.1f} %" if h.get("shifted") else ""))
        L.append("- Per epoch (mean of its snapshots): " + " · ".join(f"{x:.1f}" for x in per_ep))
    if h.get("cooper_all"):
        ep, al = by_epoch(h["cooper_points"], h["cooper_all"])
        _, pr = by_epoch(h["cooper_points"], h["cooper_proportion"])
        m = ep > a["epochs"] - 3
        L.append(f"- BindsNET-style estimate on the training stream (windows of {h['cooper_update_interval']} images), mean of the last 3 "
                 f"epochs: \"all\" {al[m].mean():.1f} %, \"proportion\" {pr[m].mean():.1f} %")
    if f:
        L.append(f"- **Unassigned at the end: {f['unassigned_neurons']:,} of {s['neurons']:,} neurons** (never fired on the "
                 f"{f['assign_images']:,} labelling images of the final test, so they cast no votes)")
    elif h.get("unassigned"):
        L.append(f"- **Unassigned at the last snapshot: {h['unassigned'][-1]:,} of {s['neurons']:,} neurons** (labels from "
                 f"{a['assign_images']:,} training images; run with `--final-test` for the count on all 60,000)")
    hj = info.get("hijack")
    if hj:
        L.append(f"- Hijacking diagnostics ({hj['windows']} windows of {hj['window_images']:,} images): {hj['recruited']:,} neurons "
                 f"recruited (top-100 weight share ≥ 0.35), {hj['untrained_end']:,} still untrained at the end; hijacker index "
                 f"(share of a window's weight change carried by its 20 biggest movers) median {hj['index_median']:.2f}, last "
                 f"{hj['index_last']:.2f}")
        for i, w in enumerate(hj["hijack_windows"], 1):
            L.append(f"- Hijacker window {i} (`hijack_window_{i}.png`): training images {w['start']:,}–{w['end']:,}; neuron "
                     f"{w['top_neuron']} was recruited in it and fired {100 * w['top_share']:.1f} % of its spikes "
                     f"({w['top_share'] * s['neurons']:.0f}× a fair share)")
        if not hj["hijack_windows"]:
            L.append("- No hijacker window was found (no window whose most active neuron was recruited in it)")
    th = info["theta_above_base"]
    L.append(f"- θ at the end: median {th['median']:.2f} mV, 90th percentile {th['p90']:.2f} mV, max {th['max']:.2f} mV")
    L.append(f"- Run time: {info['minutes']:.0f} min (training {info['train_minutes']:.0f} min; per epoch "
             + " · ".join(f"{x / 60:.0f}" for x in h.get("epoch_seconds", [])) + " min)")
    files = ["`run.json` (every setting and number above)", "`model.npz` (weights, thresholds" + (", final labels)" if f else ")"),
             "`accuracy-time_*.png` / `.npz` (snapshot and BindsNET-style curves)"]
    if f:
        files.append("`confusion_matrix_*.png` (final test)")
    if a["templates"]:
        files.append("`theta_templates.png` (every neuron's weights and θ)")
    if info.get("hijack"):
        files.append("`activity_by_recruitment.png`, `hijack_window_*.png`, `neuron_counts.png`, `hijacker_index.png`, "
                     "`winner_age.png` and `hijack.npz` (hijacking diagnostics, windows of "
                     f"{info['hijack']['window_images']:,} training images)")
    L.append("\nFiles: " + ", ".join(files) + ".")
    if (run_dir.parent / "README.md").exists():
        L.append("\nThe batch's README (one folder up) has the questions behind this run.")
    (run_dir / "README.md").write_text("\n".join(L) + "\n")

def save_run(model: DiehlAndCookNetwork, run_dir: Path, device: torch.device, final: dict | None, labels: np.ndarray | None,
             train_minutes: float, minutes: float) -> None:
    th = (model.neurons.theta - model.neurons.theta_base).detach().cpu().numpy()  # type: ignore
    info = {"run_name": run_dir.name,
            "command": "python " + Path(__file__).name + ("" if len(sys.argv) < 2 else " " + shlex.join(sys.argv[1:])),
            "args": vars(ARGS), "settings": _settings(model), "history": HISTORY, "final_test": final,
            "theta_above_base": {"median": float(np.median(th)), "p90": float(np.percentile(th, 90)), "max": float(th.max())},
            "train_minutes": train_minutes, "minutes": minutes, "hardware": _hardware(device),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hijack": save_hijack(run_dir, model, final) if HIJACK else None}
    (run_dir / "run.json").write_text(json.dumps(info, indent=1, default=float))
    np.savez_compressed(run_dir / "model.npz", weights=model.synapses.weight.detach().cpu().numpy().astype(np.float32),
                        theta=model.neurons.theta.detach().cpu().numpy().astype(np.float32),  # type: ignore
                        labels=labels if labels is not None else np.zeros(0, dtype=np.int64))
    write_run_readme(run_dir, info)

if __name__ == '__main__':
    if torch.backends.mps.is_available():
        device: torch.device = torch.device("mps")
        print("Using MPS.")
    elif torch.cuda.is_available():
        device: torch.device = torch.device("cuda")
        print("Using CUDA.")
    else:
        device: torch.device = torch.device("cpu")
        print("Using CPU.")
    
    # NEW: this run's folder, results/<run name>/ (or inside --results-dir). The figures, run.json, model.npz and the run's
    # README.md go there: output_dir is the module-level folder that the plotting functions write to.
    run_name: str = (f"single_n{ARGS.neurons}" + (f"_k{ARGS.k}" if ARGS.k else "")
                     + (f"_tp{ARGS.theta_plus:g}" if ARGS.theta_plus is not None else "")
                     + (f"_tau{ARGS.theta_tau / 1000:g}k" if ARGS.theta_tau is not None else "") + f"_ep{ARGS.epochs}" + (f"_seed{ARGS.seed}" if ARGS.seed is not None else "")
                     + ("_SMOKE" if ARGS.smoke else "") + time.strftime("_%Y%m%d-%H%M%S"))
    output_dir = script_dir / (ARGS.results_dir or "results") / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"run folder: {output_dir}")
    run_start: float = time.time()

    model: DiehlAndCookNetwork = DiehlAndCookNetwork(ARGS.neurons).to(device)
    if ARGS.k:
        model.neurons.k_winners = int(ARGS.k)   # NEW (--k): k winners per image
    if ARGS.theta_plus is not None:                  # NEW (--theta-plus)
        model.neurons.theta_plus = float(ARGS.theta_plus)
    if ARGS.theta_tau is not None:                   # NEW (--theta-tau, in images): theta decays once per step, and one step
        tau_steps = ARGS.theta_tau * 350 / train_loader.batch_size   # advances a whole batch by 1 ms (350 steps per 32 images)
        model.neurons.theta_decay = math.exp(-1.0 / tau_steps)
    model.train() # This probably doesn't make a difference.
    train(
        model=model,
        train_loader=train_loader,
        snapshot_assign_loader=snapshot_assign_loader,
        snapshot_eval_loader=snapshot_eval_loader,
        test_loader=test_loader,
        device=device,
        num_epochs=ARGS.epochs,
        num_steps=350,
        track_accuracy_curve=True,
        track_dominant_neuron=False,
        generate_confusion_matrix=False,
        visualize_templates=ARGS.templates,
        snapshot_interval=ARGS.snapshot_interval,
        max_batches=ARGS.max_batches,
        window_interval=ARGS.window_interval,
        hijack_diagnostics=not ARGS.no_hijack_plots
    )
    train_minutes: float = (time.time() - run_start) / 60
    final, final_labels = final_test(model, device, 350, ARGS.final_assign_images, ARGS.final_test_images) if ARGS.final_test else (None, None)
    save_run(model, output_dir, device, final, final_labels, train_minutes, (time.time() - run_start) / 60)
    print(f"run finished in {(time.time() - run_start) / 60:.1f} min | "
          + (f"final test accuracy {final['accuracy']:.2f}% | " if final else "") + f"{output_dir}")
