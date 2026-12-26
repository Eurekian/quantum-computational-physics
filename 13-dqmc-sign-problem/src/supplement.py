# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Plot exact number-sector probabilities and within-chain bin means."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .plotting import check_bbox_overlaps

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, ORANGE, GREY = '#205982','#047967','#bd5317','#655982'


def save(fig, name, bounds):
    for ax in fig.axes:
        ax.spines[['right','top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dbe2e6',lw=.7)
    fig.tight_layout(pad=1.2)
    bounds[name] = check_bbox_overlaps(fig,name)
    if not bounds[name]['ok']:
        raise ValueError(bounds[name])
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=190,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)


def main():
    def read(name):
        return json.loads((ROOT/'logs'/name).read_text())
    bounds = read('bbox_check.json')
    rows = read('extensions.json')['fluctuations']
    fig,axes = plt.subplots(1,4,figsize=(9.3,2.65),sharey=True)
    for ax,row in zip(axes,rows,strict=True):
        p = row['sectors']
        assert len(p)==9 and abs(sum(p)-1)<1e-12 and min(p)>=0
        ax.bar(range(9),p,color=[TEAL if i==4 else BLUE for i in range(9)],width=.8)
        ax.set(xticks=range(0,9,2),ylim=(0,1.04),title=rf"$\mu={row['mu']}$")
    axes[0].set_ylabel(r"$P(\hat N=m)$")
    fig.supxlabel("Particle number  $m$",fontsize=10)
    save(fig,'particle_sectors',bounds)
    rows = [v for v in read('attractive_bins.json') if v['observable']=='n' and v['mu']>0]
    fig,axes = plt.subplots(1,2,figsize=(9.3,2.9),sharey=True)
    for ax,row in zip(axes,rows,strict=True):
        means = np.array(row['bin_means'])
        assert means.shape==(4,5) and abs(means.mean()-row['mean'])<1e-12
        ax.axhline(0,color='#333333',ls='--',lw=1.1)
        for j,color in enumerate([BLUE,TEAL,ORANGE,GREY]):
            xx = j+1+np.linspace(-.2,.2,5)
            y = means[j]-row['finite']
            ax.scatter(xx,y,color=color,s=22,zorder=3)
            ax.hlines(y.mean(),j+.72,j+1.28,color=color,lw=2)
        ax.set(xticks=range(1,5),xlim=(.5,4.5),title=rf"$\mu={row['mu']}$")
    axes[0].set_ylabel(r"Bin density $-\,n_L$")
    fig.supxlabel("Independent chain",fontsize=10)
    save(fig,'chain_bins',bounds)
    (ROOT/'logs/bbox_check.json').write_text(json.dumps(bounds,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()
