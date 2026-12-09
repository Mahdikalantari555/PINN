import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = '/home/mahdi/RS/Thesis/PINN/scratch/results/gapfill/figures'
import os
os.makedirs(OUT, exist_ok=True)

ts = pd.read_csv('/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/timeseries/field_timeseries.csv')
pred = pd.read_csv('/home/mahdi/RS/Thesis/PINN/scratch/results/gapfill/e1_predictions_2025.csv')
ts['date'] = pd.to_datetime(ts['date'])
pred['date'] = pd.to_datetime(pred['date'])

FIELDS = [185, 238, 230]
COLORS = {'NDVI':'#22c55e','SAVI':'#3b82f6','EVI2':'#f59e0b','NDMI':'#8b5cf6'}
FIELD_COLORS = {185:'#22c55e', 238:'#3b82f6', 230:'#f59e0b'}

# ============================================================
# Figure 1: Multi-index Growth Timeline
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
for ax, fid in zip(axes, FIELDS):
    d = ts[(ts['field']==fid)&(ts['sensor']=='L30')].sort_values('date')
    for col in ['NDVI','SAVI','EVI2','NDMI']:
        ax.plot(d['date'], d[col], label=col, color=COLORS[col], linewidth=1.0, alpha=0.7)
    ax.set_title(f'Field {fid}', fontsize=12, fontweight='bold')
    ax.set_ylabel('Index value')
    ax.set_ylim(-0.1, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    # date labels on every panel
    ax.tick_params(axis='x', rotation=30, labelbottom=True)
axes[-1].set_xlabel('Date')
# hold x-axis to the real data extent (2020-01 .. 2025-12) so ticks don't spill into 2026
_all_dates = pd.concat([ts[(ts.field == f)]['date'] for f in FIELDS])
for _ax in axes:
    _ax.set_xlim(_all_dates.min(), _all_dates.max())
fig.suptitle('Multi-index Growth Timeline (L30 sensor, 2020-2025)', fontsize=14, fontweight='bold')
plt.tight_layout()
for ext in ['png','pdf','svg']:
    fig.savefig(f'{OUT}/fig1_multiindex.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
print('Fig 1 done')

# ============================================================
# Figure 2: NDVI Gap Reconstruction
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
for ax, fid in zip(axes, FIELDS):
    d = pred[pred['field']==fid].sort_values('date')
    ax.scatter(d['date'], d['ndvi_obs'], s=10, color='#22c55e', label='Observed', zorder=3, alpha=0.6)
    ax.plot(d['date'], d['calendar'], color='#3b82f6', linewidth=1.2, label='Calendar interp', alpha=0.8)
    ax.plot(d['date'], d['learned_ridge'], color='#f59e0b', linewidth=1.2, label='Ridge', alpha=0.8, linestyle='--')
    ax.set_title(f'Field {fid} — NDVI Gap Reconstruction (2025)', fontsize=12, fontweight='bold')
    ax.set_ylabel('NDVI')
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    ax.tick_params(axis='x', rotation=30, labelbottom=True)
axes[-1].set_xlabel('Date')
fig.suptitle('NDVI Gap Reconstruction: Observed vs Predicted', fontsize=14, fontweight='bold')
plt.tight_layout()
for ext in ['png','pdf','svg']:
    fig.savefig(f'{OUT}/fig2_gap_reconstruction.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
print('Fig 2 done')

# ============================================================
# Figure 3: Cross-Farm Evaluation (consistent colors)
# ============================================================
field_mae = []
for fid in sorted(pred['field'].unique()):
    d = pred[pred['field']==fid]
    mae = np.mean(np.abs(d['ndvi_obs'] - d['calendar']))
    field_mae.append((fid, mae))
field_mae.sort(key=lambda x: x[1])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fids = [f[0] for f in field_mae]
maes = [f[1] for f in field_mae]
colors = [FIELD_COLORS.get(f, '#64748b') for f in fids]
ax1.barh(range(len(fids)), maes, color=colors)
ax1.set_yticks(range(len(fids)))
ax1.set_yticklabels([str(f) for f in fids], fontsize=8)
ax1.set_xlabel('MAE (NDVI units)')
ax1.set_title('Cross-Farm: MAE by Field (highlighted = selected)', fontweight='bold')
ax1.grid(True, alpha=0.3, axis='x')
# legend for highlighted
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=FIELD_COLORS[f], label=f'Field {f} (selected)') for f in FIELDS] + [Patch(facecolor='#64748b', label='Other fields')]
ax1.legend(handles=legend_elements, fontsize=8, loc='lower right')

# Right: MAE vs observation density
gap_data = []
for fid in FIELDS:
    d = pred[pred['field']==fid].sort_values('date')
    d['month'] = d['date'].dt.month
    for m, g in d.groupby('month'):
        if len(g) > 5:
            mae = np.mean(np.abs(g['ndvi_obs'] - g['calendar']))
            gap_data.append((fid, m, mae, len(g)))

for fid in FIELDS:
    gd = [(g[2], g[3]) for g in gap_data if g[0]==fid]
    if gd:
        maes_g = [g[0] for g in gd]
        ns = [g[1] for g in gd]
        ax2.scatter(ns, maes_g, label=f'Field {fid}', s=60, alpha=0.7, color=FIELD_COLORS[fid])
ax2.set_xlabel('Observations per month')
ax2.set_ylabel('MAE (NDVI units)')
ax2.set_title('MAE vs Observation Density', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
for ext in ['png','pdf','svg']:
    fig.savefig(f'{OUT}/fig3_crossfarm.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
print('Fig 3 done')

# ============================================================
# Figure 4: Physics-Informed Architecture (with legend)
# ============================================================
fig, ax = plt.subplots(figsize=(13, 9))
ax.set_xlim(0, 11)
ax.set_ylim(0, 9)
ax.axis('off')

def draw_box(x, y, w, h, text, edge_color, status_color, status_label):
    rect = plt.Rectangle((x, y), w, h, facecolor='#1e293b', edgecolor=edge_color, linewidth=2, zorder=2)
    ax.add_patch(rect)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=8, color='#e2e8f0', zorder=3)
    dot = plt.Circle((x+w-0.12, y+h-0.12), 0.10, color=status_color, zorder=4)
    ax.add_patch(dot)

# Layer 0
draw_box(0.3, 7.8, 2.4, 0.7, 'Satellite Optical\nNDVI, SAVI, EVI2', '#334155', '#22c55e', 'done')
draw_box(3.2, 7.8, 2.4, 0.7, 'Weather\nAGDD, VPD, Temp', '#334155', '#22c55e', 'done')
draw_box(6.1, 7.8, 2.4, 0.7, 'Radar (S1)\nVV, VH (proposed)', '#334155', '#f59e0b', 'proposed')

# Layer 1
draw_box(1.7, 6.3, 2.4, 0.7, 'Pixel-level Indices\nper-pixel median', '#334155', '#22c55e', 'done')
draw_box(5.0, 6.3, 2.4, 0.7, 'Stage-1 Tensor\nAGDD, f_T', '#334155', '#22c55e', 'done')

# Layer 2 (physics core)
draw_box(0.3, 4.5, 2.0, 0.8, 'Phenology Phase\nAGDD bounds\nHarvest reset', '#38bdf8', '#22c55e', 'done')
draw_box(2.6, 4.5, 2.0, 0.8, 'Biomass Step\nConditional growth', '#38bdf8', '#22c55e', 'done')
draw_box(4.9, 4.5, 2.0, 0.8, 'RUE Prior\n1.80/1.65 g/MJ', '#38bdf8', '#22c55e', 'done')
draw_box(7.2, 4.5, 2.0, 0.8, 'Water Stress f_W\n(proposed)', '#38bdf8', '#f59e0b', 'proposed')

# Layer 3
draw_box(1.2, 2.8, 2.2, 0.7, 'Gap-fill\nCalendar interp', '#334155', '#22c55e', 'done')
draw_box(4.0, 2.8, 2.2, 0.7, 'Physics Residual\n(proposed)', '#334155', '#f59e0b', 'proposed')
draw_box(6.8, 2.8, 2.2, 0.7, 'LOYO Check\n0 valid rows', '#334155', '#22c55e', 'done')

# Layer 4
draw_box(2.0, 1.0, 2.5, 0.7, 'Evaluation\nGates D2-D8\nFallback A2', '#334155', '#22c55e', 'done')
draw_box(5.0, 1.0, 2.5, 0.7, 'Blocked\nNeeds labels', '#334155', '#ef4444', 'blocked')

# Legend
ax.text(0.3, 0.3, 'Legend:  ', fontsize=9, color='#e2e8f0', fontweight='bold')
for i, (color, label) in enumerate([('#22c55e','Implemented'),('#f59e0b','Proposed'),('#ef4444','Blocked (needs labels)')]):
    dot = plt.Circle((1.2 + i*2.2, 0.35), 0.10, color=color, zorder=4)
    ax.add_patch(dot)
    ax.text(1.35 + i*2.2, 0.3, label, fontsize=8, color='#e2e8f0', va='center')

# Arrows
for (x1,y1,x2,y2) in [(1.5,7.8,2.9,7.0),(4.4,7.8,4.4,7.0),(7.3,7.8,6.2,7.0),
                        (2.9,6.3,1.3,5.3),(6.2,6.3,3.7,5.3),(6.2,6.3,6.0,5.3),(6.2,6.3,8.2,5.3),
                        (1.3,4.5,2.3,3.5),(3.7,4.5,5.1,3.5),(6.0,4.5,5.1,3.5),(8.2,4.5,7.9,3.5),
                        (2.3,2.8,3.25,1.7),(5.1,2.8,6.25,1.7)]:
    ax.annotate('', xy=(x2,y2), xytext=(x1,y1), arrowprops=dict(arrowstyle='->', color='#475569', lw=1.2))

ax.set_title('Physics-Informed Architecture (Conceptual)', fontsize=14, fontweight='bold', color='#38bdf8')
plt.tight_layout()
for ext in ['png','pdf','svg']:
    fig.savefig(f'{OUT}/fig4_architecture.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
print('Fig 4 done')
print('ALL FIGURES REGENERATED')
