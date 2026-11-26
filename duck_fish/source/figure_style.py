import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


WIDTH_MM=210-2*25.4
WIDTH_IN=WIDTH_MM/25.4

def apply():
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],
        'mathtext.fontset':'cm','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,
        'ytick.labelsize':8,'legend.fontsize':8,'axes.unicode_minus':False,
        'axes.formatter.use_mathtext':True,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,
        'savefig.facecolor':'white','figure.facecolor':'white'})
