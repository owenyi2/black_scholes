import matplotlib.pyplot as plt
import numpy as np

from black_scholes.utils import *

C158_3M = Call(158, 0.25) 
C160_3M = Call(160, 0.25)
C162_3M = Call(162, 0.25)

butterfly_158_160_172_3M = C158_3M - 2 * C160_3M  + C162_3M 

C150_3M = Call(150, 0.25) 
P150_3M = Put(150, 0.25)

C150_6M = Call(150, 0.5)

straddle_150_3M = C150_3M + P150_3M
# print(straddle_150_3M.price(140, 0.125, 0.03, 0.2))

calendar_150_3M_6M = C150_6M - C150_3M

# TODO
# right now we have the capability to plot dV/dX against X
# We want to deal with situations where you want to plot dV/dX against Z
# E.g. I want to see theta (dV/dt) against S
# I still want to use np.gradient so, i think the strat is to Lerp the results from np.gradient

# So actually contract might be the wrong abstraction for PlotVs.contract
# because we may want to plot a risk characteristic as y-axis instead of Price
# No i think PlotVs shoudl still need a contract variable is still fine
# When we replace str with Enum, we can do creative things like y = (Enum.V, Enum.t) do mean dV/dt and x = Enum.S so y is a Tuple[Enum, Enum] | Enum and x is Enum
# and based on this some utility functions that tell PlotVs how to create an ArrayFn given the shape of y and x 

fig, ax = plt.subplots(2, 1)
defaults: dict[str, Union[float, SliderArgs]]  = {
        # "r": SliderArgs(valmin = 0, valinit = 0.03, valmax = 0.4),
        "r": 0.03,
        "sigma": SliderArgs(valmin = 0.00001, valinit = 0.4, valmax = 1),
        "t": SliderArgs(valmin=0.0, valinit=0.0, valmax=0.25),
        }

plotter = PlotVs(
    calendar_150_3M_6M,
    0.25,
    defaults,
    "S", # TODO: test that this works with t or sigma as the x-axis
    # Reproduce the Theta vs. Time for different moneyness plots
    np.linspace(120, 180, 500),
        )

# We should pass in the contract in the init
# otherwise we are typing in the contract multiple times


plotter.plot(fig, ax[0])
plotter.show_expiry(ax[0])
plotter.plot_gradient(ax[1])
plotter.show_gradient_expiry(ax[1])
# plotter.plot(fig, ax, straddle_150_3M)
# plotter.show_expiry(ax, straddle_150_3M, 0.25)
plt.show()


