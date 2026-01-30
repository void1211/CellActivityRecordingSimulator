"""Visualization functions for plots."""

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Optional
from probeinterface import Probe
from probeinterface.plotting import plot_probe

from ..models.unit import Unit
from ..models.contact import Contact


def plot_ground_truth_units(
    units: List[Unit],
    ax: Optional[plt.Axes] = None,
    with_id: bool = False,
    with_group: bool = False,
    with_probe: bool = False,
    probe: Optional[Probe] = None,
    dimension: str = "2D",
    is_show: bool = True,
):
    """Plot ground truth units.
    
    Args:
        units: List of Unit objects
        ax: Matplotlib axes (optional)
        with_id: Show unit IDs
        with_group: Show group IDs
        with_probe: Show probe
        probe: Probe object
        dimension: "2D" or "3D"
        is_show: Show plot immediately
    """
    if ax is None:
        fig = plt.figure(figsize=(6, 6))
    else:
        fig = ax.get_figure()

    if dimension == "2D":
        ax = fig.add_subplot(1, 1, 1)
    elif dimension == "3D":
        ax = fig.add_subplot(1, 1, 1, projection='3d')

    if with_probe and probe is not None:
        plot_probe(probe, ax=ax)
    
    if dimension == "2D":
        for unit in units:
            ax.scatter(unit.x, unit.y, marker='o', color='blue')
            if with_id:
                ax.text(unit.x, unit.y, f'{unit.id}', color='red')
            if with_group:
                ax.text(unit.x, unit.y, f'{unit.group}', color='green')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        
    elif dimension == "3D":
        for unit in units:
            ax.scatter(unit.x, unit.y, unit.z, marker='o', color='blue')
            if with_id:
                ax.text(unit.x, unit.y, unit.z, f'{unit.id}', color='red')
            if with_group:
                ax.text(unit.x, unit.y, unit.z, f'{unit.group}', color='green')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
    else:
        raise ValueError(f"Invalid dimension: {dimension}")

    ax.set_title('Units')
    fig.tight_layout()

    if is_show:
        plt.show()
        return None
    else:
        plt.close()
        return fig


def plot_signals(
    contacts: List[Contact],
    ax: Optional[plt.Axes] = None,
    time: List[float] = [0, 1],
    signal_type: str = "raw",
    fs: float = 30_000,
    is_title: bool = True,
    title: str = "Signal",
    is_xlabel: bool = True,
    is_ylabel: bool = True,
    ylabel: str = "Amplitude",
    xlabel: str = "Time (samples)",
):
    """Plot signals from contacts.
    
    Args:
        contacts: List of Contact objects
        ax: Matplotlib axes (optional)
        time: Time range [start, end] in seconds
        signal_type: Type of signal to plot
        fs: Sampling frequency
        is_title: Show title
        title: Title text
        is_xlabel: Show x-axis label
        is_ylabel: Show y-axis label
        ylabel: Y-axis label
        xlabel: X-axis label
    """
    if ax is None:
        fig, axes = plt.subplots(len(contacts), 1, figsize=(12, 8), sharex=True)
        if len(contacts) == 1:
            axes = [axes]
    else:
        fig = ax.get_figure()
        axes = [ax]

    for i, contact in enumerate(contacts):
        if ax is None:
            current_ax = axes[i]
        else:
            current_ax = ax
            
        signal = contact.get_signal(signal_type, fs)
        start_idx = int(time[0] * fs)
        end_idx = int(time[1] * fs)
        
        if len(signal) > end_idx:
            signal_segment = signal[start_idx:end_idx]
        else:
            signal_segment = signal[start_idx:]
            
        current_ax.plot(signal_segment)
        if is_title:
            current_ax.set_title(title)
        if is_ylabel:
            current_ax.set_ylabel(ylabel)
        
    if ax is None:
        if is_xlabel:
            axes[-1].set_xlabel(xlabel)
        fig.tight_layout()
    else:
        if is_xlabel:
            ax.set_xlabel(xlabel)
    
    plt.show()


def plot_contacts(
    contacts: List[Contact],
    **kwargs,
):
    """Plot contact positions.
    
    Args:
        contacts: List of Contact objects
        **kwargs: Additional arguments for plotting
    """
    # Placeholder - implement as needed
    pass


def plot_spikes(
    units: List[Unit],
    **kwargs,
):
    """Plot spike times.
    
    Args:
        units: List of Unit objects
        **kwargs: Additional arguments for plotting
    """
    # Placeholder - implement as needed
    pass
