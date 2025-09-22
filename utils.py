import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np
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

SliderArgs = NamedTuple('SliderArgs', [('valmin', float), ('valmax', float), ('valinit', float)])

class PlotVs:
    def __init__(self, # tuple[float, float, float] is gross, replace with struct or enum (e.g. to distinguish between single value and range of value)
                 contract: Contract,
                 expiry: float,
                 aux_inputs: dict[str, Union[float, SliderArgs]],
                 x_label: str, # TODO: replace str with enum
                 x: npt.NDArray[np.float64],
                 ):
        self.contract = contract 
        self.expiry = expiry
        self.x_label = x_label
        self.x = x
        self.aux_inputs = aux_inputs
 
        self.kwargs: dict[str, ArrayLike] = { 
            k: v if isinstance(v, float) else v.valinit for k, v in self.aux_inputs.items() 
                       }
        self.kwargs[x_label] = x

        self.line = None
        self.gradline = None
        
    def plot(self,
             fig: mpl.figure.Figure,
             ax: mpl.axes.Axes,
             ):

        contract_price = self.contract.price(**self.kwargs) 
        self.line, = ax.plot(self.x, contract_price)
        fig.subplots_adjust(bottom=0.25)

        self.sliders = {}
        ax_position = ax.get_position()
        x0, y0, width, height = ax_position.bounds
        
        slider_height = 0.02
       
        y0 = y0 + height + 3 * slider_height
        fig.subplots_adjust(top = y0 - 0.1) 

        def update(val: float): 
            for label, slider in self.sliders.items():
                self.kwargs[label] = slider.val

            contract_price = self.contract.price(**self.kwargs)
            self.line.set_ydata(contract_price)
            if self.gradline is not None:
                self.gradline.set_ydata(np.gradient(contract_price, self.x))


            fig.canvas.draw_idle()

        for label, v in self.aux_inputs.items():
            if isinstance(v, float):
                continue

            slider = Slider(
                ax = fig.add_axes(
                        # mpl.axes.Axes(fig, mpl.transforms.Bbox.from_bounds(x0, y0, width, slider_height))
                        (x0, y0, width, slider_height)
                    ),
                label = label,
                valmin = v.valmin,
                valinit = v.valinit,
                valmax = v.valmax
                    )

            self.sliders[label] = slider
             
            slider.on_changed(update)
            
            y0 += slider_height * 1.1

    def show_expiry(self,
                    ax: mpl.axes.Axes):
        kwargs = self.kwargs.copy()
        kwargs["t"] = self.expiry
        contract_price = self.contract.price(**kwargs)
        line, = ax.plot(self.x, contract_price, linestyle="dashdot", color = "black")

    def plot_gradient(self,
             ax: mpl.axes.Axes,
                      ): # TODO: generalise this so you can plot double gradient
        contract_price = self.contract.price(**self.kwargs) 
        self.gradline, = ax.plot(self.x, np.gradient(contract_price, self.x)) 
    
    def show_gradient_expiry(self,
                       ax: mpl.axes.Axes,
                       ):
        # also right now, the graph at Expiry doesn't update when r, sigma, t changes
        # for Vol spreads that's fine (same expiry) so at expiry volatility and r has no impact
        # but it really should because for a calendar spread, the expiry is when (the short duration leg) expires but the long duration leg still has intrinsic value at that point
        kwargs = self.kwargs.copy()
        kwargs["t"] = self.expiry
        contract_price = self.contract.price(**kwargs)
        line, = ax.plot(self.x, np.gradient(contract_price, self.x), linestyle="dashdot", color = "black")


