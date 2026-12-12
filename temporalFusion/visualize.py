import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from voxel_grid import GRID_MIN, GRID_MAX, NUM_CLASSES, grid_to_prediction

# Qualitative comparison
# Semantic color palette from SurroundOcc, tools/visual.py
COLORS = np.array([
    [0,0,0], [255,120,50], [255,192,203],
    [255,255,0], [0,150,245], [0,255,255],
    [200,180,0], [255,0,0], [255,240,150],
    [135,60,0], [160,32,240], [255,0,255],
    [139,137,137], [75,0,75], [150,240,80],
    [230,230,250], [0,175,0]
]) / 255.0

CLASS_NAMES = ['empty', 'barrier', 'bicycle', 'bus', 'car',
    'construction vehicle', 'motorcycle', 'pedestrian',
    'traffic cone', 'trailer', 'truck', 'driveable surface',
    'other flat', 'sidewalk', 'terrain', 'manmade', 'vegetation']

# Filter out empty and ignored voxels
def visible_points(prediction, classes=None):
    if prediction.ndim == 3:
        prediction = grid_to_prediction(prediction)
    labels = prediction[:,3]
    valid = (labels > 0) & (labels < NUM_CLASSES)
    if classes is not None:
        valid &= np.isin(labels, classes)
    return prediction[valid]

# Set the scale and limits across plots
def setup_axes(ax, title):
    ax.set_title(title)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_xlim(GRID_MIN[0],GRID_MAX[0])
    ax.set_ylim(GRID_MIN[1],GRID_MAX[1])
    if ax.name == '3d':
        ax.set_zlabel('Z (m)')
        ax.set_zlim(GRID_MIN[2], GRID_MAX[2])
        ax.set_box_aspect(GRID_MAX-GRID_MIN)
        ax.view_init(elev=30, azim=-60)
    else:
        ax.set_aspect('equal')

# Plot predictions in BEV or 3D
def plot_prediction(prediction, ax=None, title='Prediction', view='bev', classes=None):
    if view not in ('bev','3d'):
        raise ValueError("view must be 'bev' or '3d'")
    if ax is None:
        fig = plt.figure(figsize=(9,8))
        ax = fig.add_subplot(111, projection='3d' if view == '3d' else None)
    points = visible_points(prediction,classes)
    x,y,z = points[:,:3].T

    # Color assignment from SurroundOcc's generate_output()
    labels = points[:,3].astype(int)
    colors = COLORS[labels]
    if ax.name == '3d':
        ax.scatter(x,y,z,c=colors,s=2,marker='s',linewidths=0,depthshade=False)
    else:
        ax.scatter(x,y,c=colors,s=3,marker='s',linewidths=0)
    setup_axes(ax,title)
    return ax

# Plot dense occupancy grids
def plot_grid(grid, ax=None, title='Occupancy grid', view='bev', classes=None):
    return plot_prediction(grid,ax,title,view,classes)


# Compare predictions side by side
def compare_predictions(predictions, titles, view='bev', classes=None, save_path=None):
    if not predictions or len(predictions) != len(titles):
        raise ValueError('Provide one title for each prediction')
    if view not in ('bev','3d'):
        raise ValueError("view must be 'bev' or '3d'")

    fig = plt.figure(figsize=(6*len(predictions),7))
    usedLabels = set()
    for i,(prediction,title) in enumerate(zip(predictions,titles)):
        ax = fig.add_subplot(1,len(predictions),i+1,projection='3d' if view == '3d' else None)
        plot_prediction(prediction,ax,title,view,classes)
        usedLabels.update(visible_points(prediction,classes)[:,3].astype(int))

    handles = [Patch(facecolor=COLORS[label],edgecolor='gray',label=CLASS_NAMES[label]) for label in sorted(usedLabels)]
    if handles:
        fig.legend(handles=handles,loc='lower center',ncol=4,fontsize=8)
        fig.tight_layout(rect=(0,0.16,1,1))
    else:
        fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path,dpi=180,bbox_inches='tight')
    return fig

# Compare frames before and after alignment
def compare_alignment(previous, aligned, current, classes=None, save_path=None):
    fig,axes = plt.subplots(1,2,figsize=(12,6))
    current = visible_points(current,classes)
    titles = ['Before alignment','After alignment']
    for ax,prediction,title in zip(axes,[previous,aligned],titles):
        points = visible_points(prediction,classes)
        ax.scatter(points[:,0],points[:,1],c='tab:orange',s=3,alpha=0.6,label='Previous')
        ax.scatter(current[:,0],current[:,1],c='tab:blue',s=3,alpha=0.6,label='Current')
        setup_axes(ax,title)
        ax.legend(loc='upper right')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path,dpi=180,bbox_inches='tight')
    return fig