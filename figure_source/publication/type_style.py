"""Shared lettering for all three scientific figures; use the distributed font files."""
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
FONTS = Path(__file__).resolve().parent/'fonts'

def set_type():
    for variant in ('regular','bold'):
        font_manager.fontManager.addfont(FONTS/f'herosfigure-{variant}.ttf')
    mpl.rcParams.update({'font.family':'Heros Figure','font.weight':'normal',
                         'font.size':7.5,'axes.titlesize':8.6,'axes.titleweight':'normal',
                         'axes.labelsize':7.5,'axes.labelweight':'normal',
                         'xtick.labelsize':7.5,'ytick.labelsize':7.5,
                         'legend.fontsize':7.5,'pdf.fonttype':42,'ps.fonttype':42})
