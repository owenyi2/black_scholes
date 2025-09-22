from utils import *

domain = {
    "S": np.linspace(100, 220, 200),
    "t": np.linspace(0, 0.25, 200),
    "sigma": np.linspace(0, 0.9, 200),
    "r": [0.07]
} 
# try to not have too many moving parts
# if you have 200 by 200 by 200 by 200 the meshgrid has 200^4 entries which is fucked
inputs = {
    "S": 160,
    "t": 0,
    "sigma": 0.3,
    "r": 0.07
}


C160_3M = Call(160, 0.25)

Delta = Greek("Delta", {"S": 1})
Theta = Greek("Theta", {"t": 1})
Gamma = Greek("Gamma", {"S": 2})

fig, ax = plt.subplots(3, 1)
fig.tight_layout()
plotter = PlotV2(C160_3M, domain, inputs, fig)
plotter.add_plot(Delta, "S", ax[0])
plotter.add_plot(Theta, "S", ax[1])
plotter.add_plot(Gamma, "t", ax[2])

plt.show()
