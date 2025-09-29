
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

# ----- Toy SSN ring attractor (didactic) -----
NE = 60
NI = 60
theta = np.linspace(-np.pi, np.pi, NE, endpoint=False)
theta_I = np.linspace(-np.pi, np.pi, NI, endpoint=False)

k_gain = 0.02
V0 = 0.0
n_power = 2.2
def r_of_v(V):
    x = np.maximum(V - V0, 0.0)
    return k_gain * (x ** n_power)

def circ_kernel(angles_from, angles_to, width):
    d = angles_to[:, None] - angles_from[None, :]
    kappa = 1.0 / (width**2 + 1e-9)
    K = np.exp(kappa*(np.cos(d) - 1.0))
    K = K / (K.sum(axis=0, keepdims=True) + 1e-9)
    return K

width_syn = 0.6
KEE = circ_kernel(theta, theta, width_syn)
KIE = circ_kernel(theta, theta_I, width_syn)
KEI = circ_kernel(theta_I, theta, width_syn)
KII = circ_kernel(theta_I, theta_I, width_syn)

W_EE = 2.1
W_IE = 2.4
W_EI = 2.3
W_II = 1.6

WEE = W_EE * KEE
WIE = W_IE * KIE.T
WEI = W_EI * KEI
WII = W_II * KII

tauE = 10.0
tauI = 8.0
dt = 0.5
T = 300.0
steps = int(T/dt)

Amax = 6.0
stim_width = 0.4
def tuned_input(angles, theta_stim=0.0):
    kappa = 1.0/(stim_width**2 + 1e-9)
    return Amax*np.exp(kappa*(np.cos(angles-theta_stim)-1.0))

def run_ssn(I_untuned=0.0, theta_stim=0.0, V_init=None):
    hE_tuned = tuned_input(theta, theta_stim)
    hI_tuned = tuned_input(theta_I, theta_stim)
    hE = hE_tuned + I_untuned
    hI = hI_tuned + I_untuned
    
    if V_init is None:
        VE = np.zeros(NE)
        VI = np.zeros(NI)
    else:
        VE, VI = V_init

    for _ in range(steps):
        rE = r_of_v(VE)
        rI = r_of_v(VI)
        dVE = (-VE + hE + (WEE @ rE) - (WEI @ rI)) / tauE
        dVI = (-VI + hI + (WIE @ rE) - (WII @ rI)) / tauI
        VE += dt * dVE
        VI += dt * dVI
        
    return VE, VI, r_of_v(VE), r_of_v(VI)

# Static example for I=+0.25, 0, -0.25
fig, ax = plt.subplots(figsize=(6, 3.6))
for I in [+0.25, 0.0, -0.25]:
    VE, VI, rE, rI = run_ssn(I_untuned=I)
    ax.plot(np.degrees(theta), rE, label=f"I={I:+.2f}")
ax.set_xlabel("Preferred firing direction [°]")
ax.set_ylabel("Firing rate [a.u.]")
ax.legend()
plt.tight_layout()
plt.savefig("SSN_ring_demo_static.png", dpi=150)
plt.close(fig)

# Animated GIF sweep
I_vals = np.linspace(+0.3, -0.3, 25)
frames = []
for I in I_vals:
    VE, VI, rE, rI = run_ssn(I_untuned=I)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(np.degrees(theta), rE)
    ax.set_ylim(0, max(0.3, 1.1*np.max(rE)))
    ax.set_xlim(-180, 180)
    ax.set_xlabel("Preferred firing direction [°]")
    ax.set_ylabel("Firing rate [a.u.]")
    ax.set_title(f"Untuned input I = {I:+.2f} (toy SSN ring)")
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.axvline(180, linestyle=":", linewidth=1)
    ax.axvline(-180, linestyle=":", linewidth=1)
    plt.tight_layout()
    fname = f"frame_{len(frames):03d}.png"
    plt.savefig(fname, dpi=120)
    plt.close(fig)
    frames.append(imageio.imread(fname))

imageio.mimsave("SSN_ring_demo.gif", frames, duration=0.12)
print("Wrote SSN_ring_demo_static.png and SSN_ring_demo.gif")
