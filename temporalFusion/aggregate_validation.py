import csv
import numpy as np

CLASSES = ['barrier', 'bicycle', 'bus', 'car', 'construction vehicle',
           'motorcycle', 'pedestrian', 'traffic cone', 'trailer', 'truck',
           'driveable surface', 'other flat', 'sidewalk', 'terrain',
           'manmade', 'vegetation']

def ratio(a, b):
    a,b = np.asarray(a),np.asarray(b)
    return np.divide(100.0*a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b != 0)

# Calculate metrics from pooled voxel counts, not averages of frame IoUs
def metrics(c):
    tp,gt,pred = c.T
    iou = ratio(tp,gt+pred-tp)
    present = gt[1:] > 0
    row = dict(IoU=float(iou[0]),
               mIoU=float(np.nanmean(iou[1:])) if np.isfinite(iou[1:]).any() else np.nan,
               mIoU_GT_present=float(iou[1:][present].mean()) if present.any() else np.nan,
               precision=float(ratio(tp[0],pred[0])), recall=float(ratio(tp[0],gt[0])),
               TP=int(tp[0]),FP=int(pred[0]-tp[0]),FN=int(gt[0]-tp[0]))
    row.update(('IoU_'+name,value) for name,value in zip(CLASSES,iou[1:]))

    for name,ids in [('potentially_dynamic',[2,3,4,5,6,7,9,10]),
                     ('movable',[1,8]),('static',[11,12,13,14,15,16])]:
        mask = gt[ids] > 0
        row[name+'_GT_present_mIoU'] = float(iou[ids][mask].mean()) if mask.any() else np.nan
    return row

# Check that semantic counts agree with the overall occupancy counts
def check_counts(c, shape):
    assert c.shape == shape and c.dtype.kind in 'iu' and np.all(c >= 0)
    assert np.all(c[...,0] <= c[...,1]) and np.all(c[...,0] <= c[...,2])
    assert np.array_equal(c[...,0,1:],c[...,1:,1:].sum(axis=-2))
    assert np.all(c[...,0,0] >= c[...,1:,0].sum(axis=-1))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        if fields:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)

#Paired bootstrap over whole scenes to account for correlated frames and voxels
# Returns 95% intervals for changes in occupancy IoU and GT present mIoU (pp)
def bootstrap(b, f, draws=2000):
    rng = np.random.RandomState(535)
    indices = rng.randint(len(b),size=(draws,len(b)))
    def scores(c):
        tp,gt,pred = np.moveaxis(c[indices].sum(axis=1),-1,0)
        iou = ratio(tp,gt+pred-tp)
        mask = gt[:,1:] > 0
        miou = np.divide(np.where(mask,iou[:,1:],0).sum(axis=1),mask.sum(axis=1),
                         out=np.full(draws,np.nan),where=mask.sum(axis=1)>0)
        return np.stack([iou[:,0],miou],axis=1)
    diff = scores(f)-scores(b)
    return np.nanpercentile(diff,[2.5,97.5],axis=0) if len(b)>1 else np.full((2,2),np.nan)

