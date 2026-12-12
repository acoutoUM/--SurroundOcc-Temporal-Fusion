import argparse
import os
import time
from pathlib import Path
import numpy as np

HISTORIES = [1, 2, 4, 8, 10, 15, 20]
START = 20
REGIONS = ['near_0_20m', 'medium_20_40m', 'far_40m_plus', 'outside', 'unblocked', 'blocked']
H15_INDEX = 1 + HISTORIES.index(15)

def save_npz(path, **data):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(path)

def run_scene(root, scene):
    from validation import load_infos, load_frames
    from validation_ablation import GROUP_WEIGHTS, reference_classes, argmax
    from alignment import lidar_to_global, relative_transform
    from voxel_grid import GRID_SHAPE, prediction_to_grid, get_voxel_centers
    from load_data import load_logits
    from probability import logits_to_probabilities, warp_probability_grid, probability_fusion
    from evaluate import get_counts
    from experiments.visibility import (read_cameras, estimate_visibility,
                                        OUTSIDE, UNBLOCKED, BLOCKED)

    results = root / 'validation_results'
    out = results / 'group_start20'
    out.mkdir(parents=True, exist_ok=True)
    pred_out = out / 'predictions'
    pred_out.mkdir(exist_ok=True)
    with np.load(results / 'ablation_H15_start20' / (scene + '.npz')) as z:
        methods = z['methods'].tolist()
        expected = z['frame_counts'][:, [methods.index('SurroundOcc'),
                                       methods.index('Group weighted probability')]].copy()
    infos = load_infos(root, scene)
    pred_dir = root / 'exports_validation' / scene
    frames = load_frames(infos, pred_dir)
    n = len(frames) - START
    assert n > 0 and expected.shape == (n, 2, 17, 3)
    poses = [lidar_to_global(f['calibrated_sensor'], f['ego_pose']) for f in frames]
    points = get_voxel_centers()
    distance = np.linalg.norm(points[:,:2], axis=1).reshape(GRID_SHAPE)
    distance_masks = [distance < 20, (distance >= 20) & (distance < 40), distance >= 40]
    counts = np.zeros((n, 1 + len(HISTORIES), 17, 3), dtype=np.int64)
    regional = np.zeros((2, 6, 17, 3), dtype=np.int64)
    changes = np.zeros(4, dtype=np.int64)
    timing = np.zeros((len(HISTORIES), 3))  # alignment, reference/fusion, argmax
    probabilities, labels = {}, {}
    saved, names = [], []
    for i in range(START, len(frames)):
        row = i - START
        frame = frames[i]
        gt = frame['ground_truth']
        original = prediction_to_grid(frame['prediction'])
        counts[row,0] = get_counts(original, gt)
        # Keep only the active 20-frame history plus the current frame
        probabilities.pop(i-21,None)
        labels.pop(i-21,None)
        for j in range(i-20,i+1):
            if j not in probabilities:
                probabilities[j] = logits_to_probabilities(load_logits(
                    pred_dir / frames[j]['lidar_filename'] / 'logits.npy'))
                labels[j] = argmax(probabilities[j])
        aligned, masks, hist_labels, warp_times = [], [], [], []
        for j in range(i-20,i):
            t = time.perf_counter()
            T = relative_transform(poses[j],poses[i])
            p, mask, lab = warp_probability_grid(probabilities[j],T,source_labels=labels[j])
            warp_times.append(time.perf_counter()-t)
            aligned.append(p)
            masks.append(mask)
            hist_labels.append(lab)
        # All history lengths use the same target frames and shared warps
        for k, h in enumerate(HISTORIES):
            timing[k, 0] += sum(warp_times[-h:])
            t = time.perf_counter()
            ref = reference_classes(labels[i], hist_labels[-h:], masks[-h:])
            fused = probability_fusion(probabilities[i], aligned[-h:], masks[-h:],
                                       alpha=GROUP_WEIGHTS[ref])
            timing[k, 1] += time.perf_counter()-t
            t = time.perf_counter()
            prediction = argmax(fused)
            timing[k, 2] += time.perf_counter()-t
            del fused
            counts[row,k+1] = get_counts(prediction, gt)
            if h == 15:
                final = prediction.copy()
        del aligned, masks, hist_labels, p, mask, lab
        # H15 must match the ablation exactly, frame by frame
        np.testing.assert_array_equal(counts[row, [0, H15_INDEX]], expected[row])
        # Estimate visibility from the baseline, not the fused prediction
        matrices, shapes = read_cameras(pred_dir / frame['lidar_filename'] / 'metadata.json')
        state = estimate_visibility(points, original != 0, matrices, shapes, 8, 1.)[0].reshape(GRID_SHAPE)
        for r, mask in enumerate(distance_masks + [state == OUTSIDE, state == UNBLOCKED, state == BLOCKED]):
            region_gt = np.where(mask, gt, 255)
            regional[0,r] += get_counts(original, region_gt)
            regional[1,r] += get_counts(final, region_gt)
        added = (original == 0) & (final != 0) & (gt != 255)
        removed = (original != 0) & (final == 0) & (gt != 255)
        changes += [np.count_nonzero(added & (gt != 0)),
                    np.count_nonzero(removed & (gt != 0)),
                    np.count_nonzero(added & (gt == 0)),
                    np.count_nonzero(removed & (gt == 0))]
        saved.append(final)
        names.append(frame['lidar_filename'])
        print('%s: %d/%d targets (H15 exact match)' % (scene, row+1, n), flush=True)
    pooled = counts.sum(axis=0)
    pair = pooled[[0, H15_INDEX]]
    np.testing.assert_array_equal(regional[:, :3].sum(axis=1), pair)
    np.testing.assert_array_equal(regional[:, 3:].sum(axis=1), pair)
    assert np.all(pooled[:,:,1] == pooled[0,:,1])
    delta = pair[1,0]-pair[0,0]
    assert delta[0] == changes[0] - changes[1]
    assert delta[2] - delta[0] == changes[2] - changes[3]
    save_npz(pred_out / (scene + '.npz'), names=np.array(names), grids=np.stack(saved))
    save_npz(out / (scene + '.npz'), counts=pooled, frame_counts=counts,
             region_counts=regional, changes=changes, timing=timing,
             histories=HISTORIES, targets=n, target_start=START)
    print('Saved:', out / (scene + '.npz'), flush=True)

def aggregate(root, scene_file):
    from aggregate_validation import metrics, check_counts, bootstrap, write_csv
    from validation_ablation import METHODS
    import pickle
    out = root / 'validation_results/group_start20'
    dest = out / 'aggregate'
    dest.mkdir(parents=True, exist_ok=True)
    scenes = scene_file.read_text().split()
    assert len(scenes) == len(set(scenes)) == 148
    all_counts, regions, timings, changes, sizes = [], [], [], [], []
    ablation_counts = []
    for scene in scenes:
        with (root / 'data/validation_pkls' / (scene + '.pkl')).open('rb') as f:
            n = len(pickle.load(f)['infos']) - START
        with np.load(out / (scene + '.npz'), allow_pickle=False) as z:
            assert int(z['targets']) == n and int(z['target_start']) == START
            assert z['histories'].tolist() == HISTORIES
            c, r = z['counts'], z['region_counts']
            check_counts(c, (8, 17, 3))
            check_counts(r, (2, 6, 17, 3))
            np.testing.assert_array_equal(z['frame_counts'].sum(axis=0), c)
            pair = c[[0,H15_INDEX]]
            np.testing.assert_array_equal(r[:, :3].sum(axis=1), pair)
            np.testing.assert_array_equal(r[:, 3:].sum(axis=1), pair)
            all_counts.append(c); regions.append(r); timings.append(z['timing'])
            changes.append(z['changes']); sizes.append(n)
        with np.load(root / 'validation_results/ablation_H15_start20' / (scene + '.npz')) as z:
            methods = z['methods'].tolist()
            method_counts = z['counts'][[methods.index(m) for m in METHODS]]
            check_counts(method_counts, (len(METHODS),17,3))
            np.testing.assert_array_equal(pair,method_counts[[METHODS.index('SurroundOcc'),METHODS.index('Group weighted probability')]])
            ablation_counts.append(method_counts)
        assert (out / 'predictions' / (scene + '.npz')).is_file()
    assert sum(sizes) == 2978
    data = np.stack(all_counts)
    total = data.sum(axis=0)
    base = metrics(total[0])
    base_scene = np.array([metrics(c[0])['IoU'] for c in data])
    rows, per_scene, runtime = [], [], []
    for k, h in enumerate([0] + HISTORIES):
        m = metrics(total[k])
        ci = bootstrap(data[:,0],data[:,k])
        delta = np.array([metrics(c[k])['IoU'] for c in data]) - base_scene
        rows.append(dict(history=h, scenes=148, targets=2978, **m,
                         delta_IoU_pp=m['IoU']-base['IoU'], delta_mIoU_pp=m['mIoU']-base['mIoU'],
                         IoU_CI_low=ci[0,0], IoU_CI_high=ci[1,0], mIoU_CI_low=ci[0,1], mIoU_CI_high=ci[1,1],
                         improved=int(np.sum(delta>0)), worse=int(np.sum(delta<0)), tied=int(np.sum(delta==0))))
        for s, c, d in zip(scenes, data, delta):
            per_scene.append(dict(scene=s, history=h, delta_IoU_pp=d, **metrics(c[k])))
        if k:
            t = np.sum(timings, axis=0)[k-1] * 1000 / sum(sizes)
            runtime.append(dict(history=h, alignment_ms=t[0], fusion_ms=t[1], argmax_ms=t[2], algorithm_ms=t.sum()))
    regional = np.sum(regions, axis=0)
    write_csv(dest/'summary.csv', rows)
    # Pool retained methods directly; no dependency on the old 11-method summary
    ablation_total = np.sum(ablation_counts,axis=0)
    write_csv(dest/'ablation_summary.csv', [dict(method=m, **metrics(c)) for m,c in zip(METHODS,ablation_total)])
    write_csv(dest/'per_scene.csv', per_scene)
    write_csv(dest/'runtime.csv', runtime)
    write_csv(dest/'regions.csv', [dict(method=m, region=name, **metrics(regional[k,r]))
              for k,m in enumerate(['SurroundOcc','Group weighted probability']) for r,name in enumerate(REGIONS)])
    write_csv(dest/'voxel_changes.csv', [dict(zip(['recovered','lost','introduced_false_positives','removed_false_positives'], np.sum(changes,axis=0)))])
    ranked = sorted((r for r in per_scene if r['history']==15), key=lambda r:r['delta_IoU_pp'])
    selected = ranked[-5:][::-1] + ranked[:5] + ranked[72:77]
    write_csv(dest/'selected_scenes.csv', [dict(scene=r['scene'], delta_IoU_pp=r['delta_IoU_pp'], group=['best','worst','median'][i//5]) for i,r in enumerate(selected)])
    make_figures(root, dest, rows, runtime, ranked, regional)
    (dest/'status.txt').write_text('COMPLETE\n148 scenes, 2978 targets; H15 matches the ablation exactly\n')
    print('H15:', rows[H15_INDEX], flush=True)
    print('Saved:', dest, flush=True)

def make_figures(root, dest, rows, runtime, ranked, regional):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from aggregate_validation import metrics
    out = dest / 'figures'
    out.mkdir(exist_ok=True)
    def save(name):
        plt.tight_layout()
        plt.savefig(out / (name + '.png'), dpi=300)
        plt.close()
    h = [r['history'] for r in rows]
    plt.figure(figsize=(7, 4))
    for metric in ['IoU', 'mIoU']:
        plt.plot(h, [r[metric] for r in rows], 'o-', label=metric)
    plt.xlabel('Historical frames'); plt.ylabel('Accuracy (%)'); plt.legend(); plt.grid(alpha=.2)
    save('group_history')
    plt.figure(figsize=(7, 4))
    for r, m in zip(runtime, rows[1:]):
        plt.scatter(r['algorithm_ms'], m['IoU'])
        plt.annotate('H%d' % r['history'], (r['algorithm_ms'], m['IoU']), xytext=(4,4), textcoords='offset points')
    plt.xlabel('Algorithm runtime (ms/frame)'); plt.ylabel('Occupancy IoU (%)'); plt.grid(alpha=.2)
    save('group_runtime_accuracy')
    base, final = rows[0], rows[H15_INDEX]
    classes = [k for k in base if k.startswith('IoU_') and not k.startswith('IoU_CI')]
    pairs = sorted((final[k]-base[k], k[4:]) for k in classes)
    plt.figure(figsize=(8, 6))
    plt.barh([k for _,k in pairs], [v for v,_ in pairs]); plt.axvline(0, color='black', linewidth=.8)
    plt.xlabel('Semantic IoU change (percentage points)'); save('group_per_class')
    for name, indices, labels in [('distance', [0,1,2], ['0–20 m','20–40 m','40+ m']),
                                  ('visibility', [4,5,3], ['Unblocked','Estimated blocked','Outside coverage'])]:
        x = np.arange(len(indices)); plt.figure(figsize=(7, 4))
        for k, method in enumerate(['SurroundOcc','Group-weighted fusion']):
            plt.bar(x+(k-.5)*.35, [metrics(regional[k,r])['IoU'] for r in indices], .35, label=method)
        plt.xticks(x, labels); plt.ylabel('Occupancy IoU (%)'); plt.legend(); save('group_'+name)
    plt.figure(figsize=(7,4))
    plt.hist([r['delta_IoU_pp'] for r in ranked], bins=20); plt.axvline(0, color='black', linestyle='--')
    plt.xlabel('Scene IoU change (percentage points)'); plt.ylabel('Scenes')
    plt.title('%d/148 scenes improved' % final['improved']); save('group_scene_distribution')
    with (dest/'ablation_summary.csv').open() as f:
        ablations = list(csv.DictReader(f))
    labels = [r['method'] for r in ablations]
    y = np.arange(len(labels)); plt.figure(figsize=(9,5))
    for i, metric in enumerate(['IoU','mIoU']):
        plt.barh(y+(i-.5)*.35, [float(r[metric]) for r in ablations], .35, label=metric)
    plt.yticks(y,labels); plt.gca().invert_yaxis(); plt.xlabel('Accuracy (%)'); plt.legend(); save('ablation_retained_methods')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene', nargs='?')
    parser.add_argument('--aggregate', action='store_true')
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('PROJECT_SCRATCH','.')))
    parser.add_argument('--scene-file', type=Path, default=Path(__file__).resolve().parent.parent/'validation_scenes_full.txt')
    args = parser.parse_args()
    root = args.root
    if args.aggregate:
        aggregate(root, args.scene_file)
    else:
        assert args.scene in args.scene_file.read_text().split()
        run_scene(root, args.scene)
