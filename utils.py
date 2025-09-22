import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np
import scipy as sp
from scipy.special import ndtr

from typing import Callable, Optional, Union, NamedTuple
import numpy.typing as npt 
import matplotlib as mpl

from abc import ABC, abstractmethod

def BS_CALL(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    return np.where(T > 0, S * ndtr(d1) - K * np.exp(-r*T)* ndtr(d2), np.maximum(S - K, 0))

def BS_PUT(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma* np.sqrt(T)
    return np.where(T > 0, K*np.exp(-r*T)*ndtr(-d2) - S*ndtr(-d1), np.maximum(K - S, 0))

ArrayLike = Union[float, npt.NDArray[np.float64]]
ArrayFn = Callable[[ArrayLike], ArrayLike]

class Contract(ABC):
    def __init__(self, expiry: float):
        self.expiry = expiry
    
    @abstractmethod
    def price(self, 
              S: ArrayLike, 
              t: ArrayLike, 
              r: ArrayLike, 
              sigma: ArrayLike) -> ArrayLike:
        """
        `t` > self.expiry is UB
        """
        pass

    def __add__(self, other: "Contract") -> "Contract":
        class CombinedContract(Contract):
            def __init__(self, contract1: Contract, contract2: Contract):
                super().__init__(min(contract1.expiry, contract2.expiry))
                self.contract1 = contract1
                self.contract2 = contract2

            def price(self, S: ArrayLike, t: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> ArrayLike:
                return self.contract1.price(S, t, r, sigma) + self.contract2.price(S, t, r, sigma)

        return CombinedContract(self, other)
    
    def __sub__(self, other: "Contract") -> "Contract":
        class CombinedContract(Contract):
            def __init__(self, contract1: Contract, contract2: Contract):
                super().__init__(min(contract1.expiry, contract2.expiry))
                self.contract1 = contract1
                self.contract2 = contract2

            def price(self, S: ArrayLike, t: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> ArrayLike:
                return self.contract1.price(S, t, r, sigma) - self.contract2.price(S, t, r, sigma)

        return CombinedContract(self, other)
    
    def __rmul__(self, other: float) -> "Contract":
        class ScaledContract(Contract):
            def __init__(self, contract: Contract):
                super().__init__(contract.expiry)
                self.scale = other
                self.contract = contract
            def price(self, S: ArrayLike, t: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> ArrayLike:
                return self.contract.price(S, t, r, sigma) * self.scale

        return ScaledContract(self)

class Call(Contract):
    def __init__(self, K: float, expiry: float):
        self.K = K
        super().__init__(expiry)

    def price(self, S: ArrayLike, 
              t: ArrayLike, 
              r: ArrayLike, 
              sigma: ArrayLike) -> ArrayLike:

        return BS_CALL(S, self.K, self.expiry - t, r, sigma)

class Put(Contract):
    def __init__(self, K: float, expiry: float):
        self.K = K
        super().__init__(expiry)

    def price(self, S: ArrayLike, t: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> ArrayLike:
        return BS_PUT(S, self.K, self.expiry - t, r, sigma)

class Greek:
    def __init__(self, name: str, diff: dict[str, int]):
        self.name = name
        self.diff = diff

class PlotV2:
    def __init__(
            self,
            contract: Contract,
            domain: dict[str, ArrayLike], # this should be collapsed to a dict[str, <some sort of object>]
            inputs: dict[str, float],
            fig: mpl.figure.Figure
    ):
        self.contract = contract
        self.domain = domain
        self.inputs = inputs

        self.mesh = dict(
            zip(
                self.domain.keys(),
                np.meshgrid(*self.domain.values(), indexing = "ij"),
            )
        )
        self.arg_order = { k: list(self.domain.keys()).index(k) for k in self.domain.keys() }
        # e.g. if self.domain.keys() was ['S', 't', 'sigma'], then self.arg_order['t'] = 1
        self.Prices = self.contract.price(**self.mesh)
        self.axes = {}
        self.fig = fig
        self.setup_fig()


    def add_plot(self, greek: Greek, x_arg: str, ax: mpl.axes.Axes):
        assert x_arg in self.domain.keys()
        # `greek` contains a dictionary which tells what to diff Price wrt and how many times
        values = self.Prices
        for arg, times in greek.diff.items(): # do the diff
            for _ in range(times):
                values = np.gradient(values, self.domain[arg], axis = self.arg_order[arg])
        # create an interpolation function to model this diff
        interp = sp.interpolate.RegularGridInterpolator(self.domain.values(), values) 

        ax.set_xlabel(x_arg)
        ax.set_ylabel(greek.name)
        inputs = np.tile(list(self.inputs.values()), (len(self.domain[x_arg]), 1))
        inputs[:, self.arg_order[x_arg]] = self.domain[x_arg]
        line, = ax.plot(self.domain[x_arg], interp(inputs))
        self.axes[greek.name] = (
            interp, x_arg, line, ax
        ) # store everything needed to draw this greek
        # x_arg a string denoting what to draw the x-axis e.g. plot Delta against Stock price what have `x = "S"`

    def update(self, val: float):
        for label, slider in self.sliders.items():
            self.inputs[label] = slider.val

        # god this code sucks
        # OK HERE's WHAT THIS CODE DOES IN PLAIN ENGLISH
        # - pls read `add_plot` first 
        # - interp takes in inputs as a 2D array
          # (n, N) for n points each N-dimensional. e.g. (S, t, sigma, r) is a 4 dimensional point
          # our inputs are of the form [[const, x, const, const] for x in self.domain(x_arg)]
          # further complicated is where `x` should go needs to be looked up via self.arg_order

        for (interp, x_arg, line, ax) in self.axes.values():
            inputs = np.tile(list(self.inputs.values()), (len(self.domain[x_arg]), 1))
            inputs[:, self.arg_order[x_arg]] = self.domain[x_arg]
            y_vals = interp(inputs)
            line.set_ydata(y_vals)
            ax.relim()      
            ax.autoscale()  
        self.fig.canvas.draw_idle()

    def setup_fig(
            self,
    ):
        self.fig.subplots_adjust(bottom=0.25)
        
        x0 = 0.1
        y0 = 0
        width = 0.8
        height = 1

        slider_height = 0.02 

        self.sliders = {}
        for label, arr in self.domain.items():
            if len(arr) <= 1:
                continue
            slider = Slider(
                ax = self.fig.add_axes((x0, y0, width, slider_height)),
                label = label,
                valmin = arr[0],
                valmax = arr[-1],
                valinit = self.inputs[label]
            )
            self.sliders[label] = slider
            slider.on_changed(lambda val: self.update(val))
            y0 += slider_height * 1.1

