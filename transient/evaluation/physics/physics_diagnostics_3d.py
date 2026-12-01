"""Memory-bounded diagnostics for an existing 3D PINTO; never trains the model.

Run ``python physics_diagnostics_3d.py --help`` or import functions in Jupyter.
Dataset IDs, rather than positions inside the test split, identify samples.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

BASE = '32x32x32_dataset_t_do_06_60_timesteps_40_examples'
MODEL = BASE + '_no_casual'
FACES = ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')
FACE_TITLES = {
    face: f"{axis} = {side}"
    for axis in "xyz"
    for side, face in enumerate((f"{axis}_min", f"{axis}_max"))
}
PLOT_STYLE = {
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.titlesize": 18,
    "legend.fontsize": 12,
}



def integration_weights(shape):
    """Tensor trapezoid weights on the node-centered unit cube; sum is one."""
    axes = []
    for n in shape:
        w = np.ones(n, dtype=np.float64) / (n - 1)
        w[[0, -1]] *= 0.5
        axes.append(w)
    return axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_training_log(path, output):
    """Read the existing trainer's raw/weighted epoch printouts, if available.

    Caller must supply a log from THIS baseline run; filenames/current source
    cannot establish historical weights. No historical losses are invented.
    """
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    model_match = re.search(r'^Model name\s*:\s*(\S+)', text, re.MULTILINE)
    if model_match and model_match.group(1) != MODEL:
        raise ValueError('Training log is for a different model')
    number = r'([-+\d.eE]+)'
    raw_pattern = re.compile(r'(train|val)\s+total=' + number + r'\s*\| raw:\s*res=' + number + r',\s*ic=' + number + r',\s*bc=' + number)
    weighted_pattern = re.compile(r'(train|val)\s+weighted:\s*res=' + number + r',\s*ic=' + number + r',\s*bc=' + number)
    weighted = list(weighted_pattern.finditer(text))
    rows = []
    for index, match in enumerate(raw_pattern.finditer(text)):
        phase, total, pde, ic, bc = match.groups()
        epochs = re.findall(r'^Epoch\s+(\d+)\s*\|', text[:match.start()], re.MULTILINE)
        row = dict(record=index, epoch=int(epochs[-1]) if epochs else -1, phase=phase,
                   total=float(total), raw_pde=float(pde), raw_ic=float(ic), raw_bc=float(bc))
        end = text.find('\n', match.end())
        # The matching weighted line immediately follows this raw loss line.
        candidate = next((m for m in weighted if m.start() >= match.end()), None)
        if candidate is not None and candidate.group(1) == phase and candidate.start() - max(end,match.end()) < 100:
            row.update(weighted_pde=float(candidate.group(2)), weighted_ic=float(candidate.group(3)), weighted_bc=float(candidate.group(4)))
        else:
            row.update(weighted_pde=float('nan'), weighted_ic=float('nan'), weighted_bc=float('nan'))
        rows.append(row)
    if not rows:
        raise ValueError('No raw training-loss records found in the supplied log')
    write_csv(output / 'historical_losses.csv', rows)
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    term_labels = {'pde': 'PDE', 'ic': 'začetni pogoj', 'bc': 'robni pogoji'}
    for phase in ('train','val'):
        subset=[r for r in rows if r['phase']==phase]
        for term,color in (('pde','C0'),('ic','C1'),('bc','C2')):
            for ax,prefix in zip(axes,('raw_','weighted_')):
                ax.plot([r['epoch'] for r in subset], [r[prefix+term] for r in subset], color=color, ls='-' if phase=='train' else '--', label=f"{'Učenje' if phase == 'train' else 'Validacija'} – {term_labels[term]}")
    for ax,title in zip(axes,('Neutežene izgube med učenjem','Utežene izgube med učenjem')):
        ax.set_title(title); ax.set_yscale('log'); ax.set_xlabel('Epoha'); ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(output/'historical_losses.png',dpi=140); plt.close(fig)
    return rows


def evaluate_points(derivatives, xyz, times, chunk_size=8, diffusion=0.1):
    """Store only four scalar fields, on CPU; reuse each spatial set across time."""
    fields = {key: np.empty((len(times), len(xyz)), dtype=np.float32)
              for key in ('u', 'ut', 'diffusion_term', 'residual')}
    for ti, time in enumerate(times):
        for start in range(0, len(xyz), chunk_size):
            stop = min(start + chunk_size, len(xyz))
            q = np.column_stack((xyz[start:stop], np.full(stop - start, time)))
            u, ut, _, lap = derivatives(q[None].astype(np.float32))
            u, ut, lap = [v.numpy().reshape(-1) for v in (u, ut, lap)]
            fields['u'][ti, start:stop] = u
            fields['ut'][ti, start:stop] = ut
            fields['diffusion_term'][ti, start:stop] = diffusion * lap
            fields['residual'][ti, start:stop] = ut - diffusion * lap
        if ti == 0 or (ti + 1) % 10 == 0 or ti == len(times) - 1:
            print(f'  PDE: time {ti + 1}/{len(times)}, t={time:.5f}, points={len(xyz)}', flush=True)
    if not all(np.isfinite(a).all() for a in fields.values()):
        raise ValueError('Nonfinite AD outputs')
    return fields


def evaluate_faces(model, ic_coords, ic_values, times, axis_points=17, chunk_size=8):
    """First derivatives only, all six faces including edges; tensor quadrature.

    Edges legitimately occur on each incident face with its respective normal.
    This quadrature includes near-wall regions absent from the old coarse grid.
    """
    import tensorflow as tf
    context = [tf.convert_to_tensor(ic_coords[..., i:i + 1], tf.float32) for i in range(4)]
    context.append(tf.convert_to_tensor(ic_values, tf.float32))

    @tf.function(input_signature=[tf.TensorSpec((1, None, 4), tf.float32)])
    def gradients(q):
        x, y, z, t = [q[..., i:i + 1] for i in range(4)]
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch([x, y, z])
            u = model([x, y, z, t] + context, training=False)
        return tf.concat(tape.gradient(u, [x, y, z]), axis=-1)

    axis = np.linspace(0, 1, axis_points)
    aa, bb = np.meshgrid(axis, axis, indexing='ij')
    w = np.ones(axis_points) / (axis_points - 1)
    w[[0, -1]] *= 0.5
    area_weights = np.outer(w, w).ravel()
    residuals = np.empty((len(times), 6, axis_points**2), np.float32)
    points = []
    for face in range(6):
        normal_axis = face // 2
        xyz = np.empty((axis_points**2, 3), np.float32)
        xyz[:, normal_axis] = face % 2
        tangent_axes = [a for a in range(3) if a != normal_axis]
        xyz[:, tangent_axes[0]] = aa.ravel()
        xyz[:, tangent_axes[1]] = bb.ravel()
        points.append(xyz)
        for ti, time in enumerate(times):
            for start in range(0, len(xyz), chunk_size):
                stop = min(start + chunk_size, len(xyz))
                q = np.column_stack((xyz[start:stop], np.full(stop - start, time)))
                grad = gradients(q[None].astype(np.float32)).numpy()[0]
                residuals[ti, face, start:stop] = grad[:, normal_axis] * (-1 if face % 2 == 0 else 1)
        print('  Boundary face finished:', FACES[face], flush=True)
    if not np.isfinite(residuals).all():
        raise ValueError('Nonfinite boundary derivatives')
    return {'normal_derivative': residuals, 'face_points': np.array(points),
            'area_weights': area_weights,
            'mse': np.mean(residuals.astype(float)**2, axis=2),
            'area_mse': np.sum(residuals.astype(float)**2 * area_weights, axis=2),
            'signed_integral': np.sum(residuals * area_weights, axis=2)}


def summarize_volumes(prediction, ground_truth, initial_condition, times):
    """Full-grid solution error and physical mass, with a fixed true IC reference."""
    weights = integration_weights(initial_condition.shape)
    initial_mass = np.sum(initial_condition * weights)
    rows = []
    for ti, time in enumerate(times):
        pred = prediction[ti].astype(float)
        gt = ground_truth[ti].astype(float)
        error = pred - gt
        gt_norm = np.linalg.norm(gt.ravel())
        mass = np.sum(pred * weights)
        gt_mass = np.sum(gt * weights)
        rows.append(dict(time=float(time), mse=float(np.mean(error**2)),
                         relative_l2=float(np.linalg.norm(error.ravel()) / gt_norm) if gt_norm else float('nan'),
                         predicted_mass=float(mass), gt_mass=float(gt_mass), initial_mass=float(initial_mass),
                         relative_mass_error=float((mass - initial_mass) / initial_mass) if initial_mass else float('nan'),
                         prediction_min=float(pred.min()), prediction_max=float(pred.max()),
                         gt_max=float(gt.max()), negative_fraction=float(np.mean(pred < 0))))
    return rows


def plot_volumes(prediction, ground_truth, ic, times, rows, output, sample_id):
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_STYLE)
    indices = sorted(set(int(np.argmin(abs(times - t))) for t in (0, 0.3, 0.6)))
    # Slice through the IC peak rather than an arbitrary central z plane.
    z = np.unravel_index(np.argmax(ic), ic.shape)[2]
    vmin = min(float(prediction[indices].min()), float(ground_truth[indices].min()), 0)
    vmax = max(float(prediction[indices].max()), float(ground_truth[indices].max()))
    error_max = float(np.max(np.abs(prediction[indices] - ground_truth[indices])))
    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 3.6 * len(indices)), squeeze=False, layout='constrained')
    for row, ti in enumerate(indices):
        for col, volume in enumerate((prediction, ground_truth, abs(prediction - ground_truth))):
            im = axes[row, col].imshow(volume[ti, :, :, z], origin='lower', extent=(0, 1, 0, 1),
                                      cmap='magma' if col == 2 else 'viridis',
                                      vmin=0 if col == 2 else vmin, vmax=error_max if col == 2 else vmax)
            axes[row, col].set_title(f'{("PINTO", "Numerična referenca", "Absolutna napaka")[col]}, t={times[ti]:.4f}')
            axes[row, col].set_xlabel('x'); axes[row, col].set_ylabel('y')
            fig.colorbar(im, ax=axes[row, col], shrink=0.8)
    fig.suptitle(f'Vzorec {sample_id} – skupna lestvica koncentracije, z = {z / (ic.shape[2] - 1):.3f}')
    fig.savefig(output / 'spatial_comparison.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    axes[0].plot(times, [r['relative_l2'] * 100 for r in rows]); axes[0].set_ylabel('Relativna napaka L2 (%)')
    axes[1].plot(times, [r['predicted_mass'] for r in rows], label='PINTO')
    axes[1].plot(times, [r['gt_mass'] for r in rows], label='Numerična referenca')
    axes[1].axhline(rows[0]['initial_mass'], color='black', ls=':', label='Referenčna začetna masa'); axes[1].set_ylabel('Skupna masa'); axes[1].legend()
    axes[2].plot(times, [r['relative_mass_error'] * 100 for r in rows]); axes[2].set_ylabel('Relativna napaka mase (%)')
    for ax in axes: ax.set_xlabel('Čas'); ax.grid(alpha=0.3)
    fig.suptitle(f'Vzorec {sample_id} – napake v celotni prostornini')
    fig.savefig(output / 'solution_and_mass.png', dpi=140); plt.close(fig)
    fig, axes=plt.subplots(1,len(indices),figsize=(5*len(indices),4),squeeze=False,layout='constrained')
    for ax,ti in zip(axes.flat,indices):
        lo=min(float(prediction[ti].min()),float(ground_truth[ti].min()))
        hi=max(float(prediction[ti].max()),float(ground_truth[ti].max()))
        bins=np.linspace(lo,hi if hi>lo else lo+1,65)
        ax.hist(prediction[ti].ravel(),bins=bins,density=True,histtype='step',label='PINTO')
        ax.hist(ground_truth[ti].ravel(),bins=bins,density=True,histtype='step',label='Numerična referenca')
        ax.set_title(f't={times[ti]:.4f}'); ax.set_xlabel('Koncentracija'); ax.set_ylabel('Gostota porazdelitve'); ax.legend()
    fig.suptitle(f'Vzorec {sample_id} – porazdelitev koncentracije v celotni prostornini')
    fig.savefig(output/'concentration_distributions.png',dpi=140); plt.close(fig)
    return [rows[i] for i in indices]


def summarize_physics(fields, times):
    rows = []
    for ti, time in enumerate(times):
        row = dict(time=float(time))
        for key in ('ut', 'diffusion_term', 'residual'):
            a = fields[key][ti].astype(float)
            row[key + '_rms'] = float(np.sqrt(np.mean(a*a)))
            row[key + '_mean'] = float(np.mean(a))
        row['pde_mse'] = row['residual_rms']**2
        # This ratio is descriptive, not a training loss; avoid division by tiny terms.
        row['relative_mismatch'] = row['residual_rms'] / max(row['ut_rms'] + row['diffusion_term_rms'], 1e-12)
        rows.append(row)
    return rows


def finite_difference_grid_diagnostic(volume, times, diffusion=0.1):
    """Independent full-original-grid check: all interior nodes, central times.

    This is a stencil approximation to the continuous PINTO PDE residual, not
    an AD substitute. No boundary padding is used and endpoints are excluded.
    One frame is processed at a time; differences are calculated in float64.
    """
    times = np.asarray(times, dtype=float)
    np.testing.assert_allclose(np.diff(times), np.diff(times)[0], rtol=1e-6)
    if len(times) < 3 or volume.shape[0] != len(times):
        raise ValueError('Need at least three matching, uniformly spaced times')
    spacing = [1/(n-1) for n in volume.shape[1:]]
    rows = []
    for i in range(1,len(times)-1):
        center=volume[i].astype(float)
        ut=(volume[i+1,1:-1,1:-1,1:-1].astype(float)-volume[i-1,1:-1,1:-1,1:-1].astype(float))/(times[i+1]-times[i-1])
        core=center[1:-1,1:-1,1:-1]
        lap=((center[2:,1:-1,1:-1]-2*core+center[:-2,1:-1,1:-1])/spacing[0]**2
             +(center[1:-1,2:,1:-1]-2*core+center[1:-1,:-2,1:-1])/spacing[1]**2
             +(center[1:-1,1:-1,2:]-2*core+center[1:-1,1:-1,:-2])/spacing[2]**2)
        terms={'ut':ut, 'diffusion_term':diffusion*lap, 'residual':ut-diffusion*lap}
        rows.extend(summarize_physics({k:v.reshape(1,-1) for k,v in terms.items()}, [times[i]]))
    return rows


def save_full_grid_check(prediction, ground_truth, times, output):
    """Save independent full-grid FD residuals for PINTO and numerical reference."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_STYLE)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for name,volume in (('PINTO',prediction),('numerical_GT',ground_truth)):
        rows=finite_difference_grid_diagnostic(volume,times)
        write_csv(output / f'pde_full_grid_fd_{name}.csv',rows)
        ax.plot([r['time'] for r in rows],[r['pde_mse'] for r in rows],label='Numerična referenca' if name == 'numerical_GT' else name)
    ax.set_xlabel('Čas (brez prvega in zadnjega koraka)')
    ax.set_ylabel('MSE ostanka PDE v notranjosti')
    ax.set_title('Preverjanje s končnimi diferencami v vseh 30³ notranjih vozliščih')
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(output/'pde_full_grid_fd.png',dpi=140); plt.close(fig)


def plot_physics(grid_rows, random_rows, boundary, times, output, sample_id):
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    for fi, ax in enumerate(axes.flat):
        ax.plot(times, boundary['mse'][:, fi], label='Povprečje kvadratov')
        ax.plot(times, boundary['area_mse'][:, fi], ls='--', label='Povprečje kvadratov, uteženo s površino')
        ax.set_title(FACE_TITLES[FACES[fi]]); ax.set_xlabel('Čas'); ax.set_ylabel('(du/dn)^2'); ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle(f'Vzorec {sample_id} – ostanki pogoja ničelnega toka na šestih ploskvah (AD)')
    fig.savefig(output / 'boundary_faces.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5), layout='constrained')
    term_labels = {'ut': '∂u/∂t', 'diffusion_term': 'D ∇²u', 'residual': 'ostanek PDE'}
    for label, rows, style in (('Vozlišča mreže', grid_rows, '-'), ('Zvezno vzorčenje', random_rows, '--')):
        axes[0].plot(times, [r['pde_mse'] for r in rows], style, label=label)
        for key, color in (('ut', 'C0'), ('diffusion_term', 'C1'), ('residual', 'C2')):
            axes[1].plot(times, [r[key + '_rms'] for r in rows], style, color=color, label=f'{label} – {term_labels[key]}')
            axes[2].plot(times, [r[key + '_rms'] for r in rows], style, color=color)
    axes[0].set_ylabel('MSE ostanka PDE'); axes[0].legend()
    axes[1].set_ylabel('RMS odvodov in ostanka'); axes[1].legend()
    axes[2].set_ylabel('RMS odvodov in ostanka'); axes[2].set_xlim(0, min(0.1, max(times)))
    axes[2].set_title('Podrobnosti na začetku')
    for ax in axes: ax.set_xlabel('Čas'); ax.grid(alpha=0.3)
    fig.suptitle(f'Vzorec {sample_id} – časovni odvod, difuzijski člen in ostanek PDE')
    fig.savefig(output / 'pde_terms.png', dpi=140); plt.close(fig)


def save_mass_budget(random_fields, boundary, physics_times, volume_rows, output, diffusion):
    """Monte Carlo volume integral + boundary quadrature: dM/dt = D int du/dn + int r.

    MC standard errors describe spatial integration uncertainty only. The exact
    identity is for the continuous PINTO, while plotted masses use grid quadrature.
    """
    residual = random_fields['residual'].astype(float)
    ut = random_fields['ut'].astype(float)
    lap = random_fields['diffusion_term'].astype(float)
    flux = diffusion * boundary['signed_integral'].sum(axis=1)
    source = residual.mean(axis=1)
    n = residual.shape[1]
    se = residual.std(axis=1, ddof=1) / np.sqrt(n)
    lap_se = lap.std(axis=1, ddof=1) / np.sqrt(n)
    rows = [dict(time=float(t), volume_mean_ut=float(ut[i].mean()),
                 boundary_diffusive_flux=float(flux[i]), volume_mean_residual=float(source[i]),
                 residual_mc_standard_error=float(se[i]), diffusion_mc_standard_error=float(lap_se[i]),
                 divergence_quadrature_gap=float(lap[i].mean() - flux[i]))
            for i, t in enumerate(physics_times)]
    write_csv(output / 'mass_budget.csv', rows)
    integrated_residual = np.trapz(residual, physics_times, axis=0)
    integrated_ut = np.trapz(ut, physics_times, axis=0)
    flux_change = float(np.trapz(flux, physics_times))
    residual_change = float(integrated_residual.mean())
    budget_summary = dict(
        boundary_contribution=flux_change,
        interior_residual_contribution=residual_change,
        residual_contribution_mc_standard_error=float(integrated_residual.std(ddof=1)/np.sqrt(n)),
        flux_plus_residual=flux_change+residual_change,
        integrated_volume_ut=float(integrated_ut.mean()),
        integrated_ut_mc_standard_error=float(integrated_ut.std(ddof=1)/np.sqrt(n)),
        actual_prediction_mass_change=float(volume_rows[-1]['predicted_mass']-volume_rows[0]['predicted_mass']),
        note='Approximate time/surface quadrature and Monte Carlo volume integrals; SE accounts for reuse of fixed points over time. Initial prediction mass bias is separate.')
    (output/'mass_budget_integrated.json').write_text(json.dumps(budget_summary,indent=2),encoding='utf-8')
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), layout='constrained')
    axes[0].plot(physics_times, ut.mean(axis=1), label='Prostorninsko povprečje uₜ (MC)')
    axes[0].plot(physics_times, flux, label='Robni tok D ∫ ∂u/∂n')
    axes[0].plot(physics_times, source, label='Prostorninsko povprečje ostanka PDE (MC)')
    axes[0].plot(physics_times, flux + source, ':', label='Robni tok + prispevek ostanka PDE')
    axes[0].fill_between(physics_times, source-2*se, source+2*se, alpha=0.15)
    vt = np.array([r['time'] for r in volume_rows])
    masses = np.array([r['predicted_mass'] for r in volume_rows])
    axes[1].plot(vt, np.gradient(masses, vt, edge_order=2), label='dM/dt po celotni mreži (končne diference)')
    axes[1].plot(physics_times, ut.mean(axis=1), label='Prostorninsko povprečje uₜ (MC)')
    for ax in axes: ax.set_xlabel('Čas'); ax.set_ylabel('Hitrost spreminjanja mase'); ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle('Masna bilanca – prispevka robnega toka in ostanka PDE')
    fig.savefig(output / 'mass_budget.png', dpi=140); plt.close(fig)
    return rows


def summarize_saved_diagnostics(output_root):
    """Rebuild the mass summaries and an evidence report without model inference."""
    output_root=Path(output_root)
    lines=['# Baseline PINTO: measured diffusion and mass errors', '',
           'No architecture changes, training, or model-weight updates were made.', '',
           'Dataset IDs 1 and 18 are test positions 4 and 2. Mass uses trapezoidal',
           'integration on the unit cube. Prediction and GT plots share fixed scales.', '']
    if (output_root/'settings.json').exists():
        settings=json.loads((output_root/'settings.json').read_text())
        lines += ['Actual evaluation settings: `'+json.dumps(settings)+'`.', '',
                  'AD grid results use a subset unless grid-points=0. The separate',
                  'finite-difference check covers every original interior node.', '']
    for sample_id,position in ((1,4),(18,2)):
        folder=output_root/f'dataset_id_{sample_id}_test_index_{position}'
        with (folder/'solution_over_time.csv').open() as handle:
            volume_rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(handle)]
        lines += [f'## Dataset ID {sample_id} (test position {position})', '',
                  '| Time | Relative L2 | PINTO mass | GT mass | Mass error |',
                  '|---|---|---|---|---|']
        for target in (0,.3,.6):
            r=min(volume_rows,key=lambda r:abs(r['time']-target))
            lines.append(f"| {r['time']:.4f} | {100*r['relative_l2']:.2f}% | {r['predicted_mass']:.6f} | {r['gt_mass']:.6f} | {100*r['relative_mass_error']:+.2f}% |")
        with np.load(folder/'physics_fields.npz') as data:
            times=data['times']
            continuous={k:data['continuous_'+k] for k in ('u','ut','diffusion_term','residual')}
            boundary={k:data[k] for k in ('signed_integral','normal_derivative','area_weights','mse','area_mse')}
            save_mass_budget(continuous,boundary,times,volume_rows,folder,.1)
            lines += ['', '| AD set | Mean PDE MSE | t=0 RMS u_t | t=0 RMS D Laplacian | t=0 RMS residual |',
                      '|---|---|---|---|---|']
            for label,prefix in (('Original-grid subset','grid_'),('Uniform continuous','continuous_')):
                fields={k:data[prefix+k] for k in ('ut','diffusion_term','residual')}
                rows=summarize_physics(fields,times)
                lines.append(f"| {label} | {np.mean([r['pde_mse'] for r in rows]):.6g} | {rows[0]['ut_rms']:.6g} | {rows[0]['diffusion_term_rms']:.6g} | {rows[0]['residual_rms']:.6g} |")
            face_means=boundary['area_mse'].mean(axis=0)
            lines += ['', 'Largest time-averaged area-weighted boundary residuals: '+
                      ', '.join(f'{FACES[i]}={face_means[i]:.5g}' for i in np.argsort(face_means)[::-1][:3])+'.', '']
        budget=json.loads((folder/'mass_budget_integrated.json').read_text())
        lines += [f"Predicted mass change from its own t=0: **{budget['actual_prediction_mass_change']:+.6f}**.",
                  f"Estimated time-integrated boundary contribution: **{budget['boundary_contribution']:+.6f}**.",
                  f"Estimated interior-residual contribution: **{budget['interior_residual_contribution']:+.6f}**",
                  f"(Monte Carlo SE {budget['residual_contribution_mc_standard_error']:.6f}).",
                  f"Their sum is {budget['flux_plus_residual']:+.6f}; quadrature/MC error prevents exact agreement.", '',
                  'A negative boundary contribution removes mass; a positive interior residual',
                  'acts like an unintended source. Initial mass bias is additional to these changes.', '',
                  f"See [{sample_id}: plots and CSVs]({folder.name}/).", '']
    lines += ['## What these diagnostics establish', '',
              '- Prediction errors accumulate even when initial-condition MSE is relatively small.',
              '- Exact zero-flux diffusion conserves mass. Both boundary violations and signed',
              '  interior residual contribute to PINTO mass error; BC MSE alone cannot explain it.',
              '- Early derivatives and curvature are large. Inspect the residual relative to both',
              '  derivative terms; decreasing absolute residual does not establish an accurate solution.',
              '- Grid and continuous results are independent coverage checks, not a proof about',
              '  unsampled coordinates. Their distributions differ near the domain walls.',
              '- Sample 18 already has an imperfect IC and very small true mass. A persistent',
              '  amplitude/background bias becomes a large relative error as the reference smooths.', '',
              '## Historical loss balance', '',
              'The original baseline log confirms weights PDE=3.5, IC=3000, BC=0.01.',
              'Its final logged epoch 2010 has training weighted losses PDE=0.16795,',
              'IC=0.87118, BC=0.00048018; validation has PDE=0.2206, IC=1.3631,',
              'BC=0.00031778. These are logged snapshots, **not losses at the exported model**:',
              'the model restored best epoch 1714, which is absent from the pasted snapshots.',
              'BC has very little scalar contribution to that objective. This suggests weak',
              'pressure on the BC term but does not quantify parameter-gradient balance.',
              'The later larger-BC run had worse solution accuracy, so these results do not',
              'justify blindly increasing BC or PDE weights.', '',
              'Historical curves and raw/weighted CSVs are in the parent diagnostic directory.',
              'See PHYSICS_DIAGNOSTICS.md at the project root for methods and limitations.']
    report=output_root/'analysis.md'
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-ids', type=int, nargs='+', default=[1, 18], help='Original dataset IDs, NOT test positions')
    parser.add_argument('--grid-points', type=int, default=1024, help='Random subset of original interior nodes; 0 = ALL 30^3 nodes (slow)')
    parser.add_argument('--continuous-points', type=int, default=1024)
    parser.add_argument('--face-axis-points', type=int, default=17)
    parser.add_argument('--chunk-size', type=int, default=8)
    parser.add_argument('--time-stride', type=int, default=1, help='Physics time subsampling; always includes first and last')
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--gpu-memory-mb', type=int, default=2048)
    parser.add_argument('--volumes-only', action='store_true', help='Analyze saved predictions without loading TensorFlow')
    parser.add_argument('--training-log', type=Path, help='Optional log from the baseline run, not the later BC=0.1 run')
    parser.add_argument('--weights', type=float, nargs=3, default=[3.5, 3000, 0.01], metavar=('PDE', 'IC', 'BC'), help='Baseline run weights; evaluation proxy, not historical training losses')
    args = parser.parse_args(argv)
    if args.chunk_size < 1 or args.continuous_points < 2 or args.face_axis_points < 2 or args.time_stride < 1 or args.grid_points < 0:
        parser.error('Counts must be positive (grid-points may be zero).')
    import matplotlib
    matplotlib.use('Agg')
    root = Path(__file__).resolve().parents[3]
    output_root = root / 'results' / (MODEL + '_diagnostics')
    output_root.mkdir(exist_ok=True)
    prediction_dir = root / 'results' / (MODEL + '_predictions')
    with np.load(root / 'saved_dataset' / (BASE + '_splits.npz')) as data:
        test_ids = data['idx_test']
    for sample_id in args.sample_ids:
        if sample_id not in test_ids:
            parser.error(f'Dataset ID {sample_id} is not in the test split {test_ids.tolist()}')
    model = None
    if not args.volumes_only:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        tf.config.set_visible_devices(gpus[:1], 'GPU')
        for gpu in gpus[:1]:
            tf.config.set_logical_device_configuration(gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=args.gpu_memory_mb)])
        from model_3d import FourierEmbedding
        model = tf.keras.models.load_model(root / 'saved_models' / (MODEL + '.keras'),
                                          custom_objects={'PINTO>FourierEmbedding': FourierEmbedding}, compile=False)
    if args.training_log:
        analyze_training_log(args.training_log, output_root)
    summary = []
    for sample_id in args.sample_ids:
        position = int(np.flatnonzero(test_ids == sample_id)[0])
        output = output_root / f'dataset_id_{sample_id}_test_index_{position}'
        output.mkdir(exist_ok=True)
        print(f'Dataset ID {sample_id}, test index {position}', flush=True)
        archive = prediction_dir / f'sample_{position}.npz'
        if archive.exists():
            with np.load(archive) as data:
                prediction, gt, ic, times = [data[k] for k in ('prediction','ground_truth','initial_condition','times')]
        else:
            # The older evaluator saved flattened .npy predictions, without GT.
            with np.load(root / 'results' / (MODEL + '_metrics.npz')) as data:
                times = data['times'].copy()
                shape = tuple(data['image_shape'].astype(int))
                diffusion = float(data['diffusion_coefficient'])
                dt_sub = float(data['dt_sub'])
                bc_mode = str(data['bc_mode'].item())
            prediction = np.load(prediction_dir / f'{MODEL}_sample_{position}.npy', mmap_mode='r').reshape((len(times),) + shape)
            with np.load(root / 'saved_dataset' / (BASE + '.npz')) as data:
                ic = data['ic_values'][sample_id].reshape(shape).copy()
            from transient.evaluation.accuracy.numerical_diffusion_solver import numerical_diffusion_solver
            gt = numerical_diffusion_solver(ic, times, dt_sub, D=diffusion, bc_mode=bc_mode)
        # Use the numerical reference already saved by the existing evaluation.
        if prediction.shape != gt.shape or prediction.shape[0] != len(times) or prediction.shape[1:] != ic.shape:
            raise ValueError('Inconsistent saved volume shapes')
        with np.load(root / 'saved_dataset' / (BASE + '.npz')) as data:
            # Load one field at a time; avoid multi-GB duplicated query tensors.
            ic_coords = data['ic_coords'][sample_id:sample_id+1].copy()
            ic_values = data['ic_values'][sample_id:sample_id+1].copy()
        np.testing.assert_allclose(ic_values.reshape(ic.shape), ic)
        np.testing.assert_allclose(times[[0,-1]], [0,0.6], atol=1e-7)
        np.testing.assert_allclose(gt[0], ic)
        rows = summarize_volumes(prediction, gt, ic, times)
        write_csv(output / 'solution_over_time.csv', rows)
        snapshots = plot_volumes(prediction, gt, ic, times, rows, output, sample_id)
        save_full_grid_check(prediction, gt, times, output)
        write_csv(output / 'selected_times.csv', snapshots)
        result = dict(dataset_id=int(sample_id), test_index=position, selected_times=snapshots,
                      gt_max_relative_mass_error=float(max(abs(r['gt_mass']/r['initial_mass']-1) for r in rows)))
        if args.volumes_only:
            summary.append(result)
            continue
        from scripts.pinto_derivatives import make_derivative_function
        derivative = make_derivative_function(model, ic_coords, ic_values)
        xyz = ic_coords[0, :, :3]
        inside = np.all((xyz > 0) & (xyz < 1), axis=1)
        grid = xyz[inside]
        rng = np.random.default_rng(args.seed)
        if args.grid_points and args.grid_points < len(grid):
            grid = grid[rng.choice(len(grid), args.grid_points, replace=False)]
        continuous = rng.uniform(np.finfo(np.float32).eps, 1-np.finfo(np.float32).eps,
                                 size=(args.continuous_points,3)).astype(np.float32)
        ti = np.unique(np.r_[np.arange(0,len(times),args.time_stride), len(times)-1])
        physics_times = times[ti]
        grid_fields = evaluate_points(derivative, grid, physics_times, args.chunk_size)
        random_fields = evaluate_points(derivative, continuous, physics_times, args.chunk_size)
        boundary = evaluate_faces(model, ic_coords, ic_values, physics_times, args.face_axis_points, args.chunk_size)
        grid_rows = summarize_physics(grid_fields, physics_times)
        random_rows = summarize_physics(random_fields, physics_times)
        write_csv(output / 'pde_original_grid.csv', grid_rows)
        write_csv(output / 'pde_continuous.csv', random_rows)
        face_rows = [dict(time=float(t), face=FACES[f], mse=float(boundary['mse'][i,f]),
                          area_mse=float(boundary['area_mse'][i,f]),
                          signed_normal_integral=float(boundary['signed_integral'][i,f]))
                     for i,t in enumerate(physics_times) for f in range(6)]
        write_csv(output / 'boundary_faces.csv', face_rows)
        plot_physics(grid_rows, random_rows, boundary, physics_times, output, sample_id)
        budget = save_mass_budget(random_fields, boundary, physics_times, rows, output, 0.1)
        # Verify the loaded model agrees with cached predictions before mixing metrics.
        cached = prediction[0].reshape(-1)[inside]
        q = np.column_stack((xyz[inside][:8], np.zeros(8)))[None].astype(np.float32)
        current = derivative(q)[0].numpy().reshape(-1)
        np.testing.assert_allclose(current, cached[:8], atol=2e-5, rtol=2e-4,
                                   err_msg='Saved volume predictions do not match the loaded model')
        np.savez_compressed(output / 'physics_fields.npz', times=physics_times, grid_points=grid,
                            continuous_points=continuous, dataset_id=sample_id, test_index=position,
                            diffusion_coefficient=0.1, seed=args.seed,
                            **{'grid_'+k:v for k,v in grid_fields.items()},
                            **{'continuous_'+k:v for k,v in random_fields.items()}, **boundary)
        raw = np.array([np.mean(grid_fields['residual'].astype(float)**2), rows[0]['mse'], boundary['mse'].mean()])
        losses = [dict(constraint=k, raw_evaluation_mse=float(v), weight=float(w), weighted_evaluation_mse=float(v*w))
                  for k,v,w in zip(('PDE','IC','BC'),raw,args.weights)]
        write_csv(output / 'loss_balance_proxy.csv', losses)
        import matplotlib.pyplot as plt
        plt.rcParams.update(PLOT_STYLE)
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for ax, key, title in zip(
            axes,
            ('raw_evaluation_mse', 'weighted_evaluation_mse'),
            ('Neuteženi MSE', 'Uteženi MSE'),
        ):
            ax.bar(['PDE', 'Začetni pogoj', 'Robni pogoji'], [r[key] for r in losses])
            ax.set_title(title)
            ax.set_yscale('log')
        fig.suptitle('Prispevki izgub pri vrednotenju')
        fig.savefig(output/'loss_balance_proxy.png',dpi=140); plt.close(fig)
        result.update(grid_points=len(grid), continuous_points=len(continuous), physics_times=physics_times.tolist(),
                      loss_balance_proxy=losses, mass_budget=budget)
        summary.append(result)
        del derivative, grid_fields, random_fields
    (output_root / ('volume_summary.json' if args.volumes_only else 'diagnostic_summary.json')).write_text(
        json.dumps(summary, indent=2), encoding='utf-8')
    (output_root / ('volume_settings.json' if args.volumes_only else 'settings.json')).write_text(
        json.dumps(vars(args),indent=2,default=str),encoding='utf-8')
    if not args.volumes_only and set(args.sample_ids) >= {1,18}:
        summarize_saved_diagnostics(output_root)
    print('Saved diagnostic results:', output_root)
    return summary


if __name__ == '__main__':
    main()
