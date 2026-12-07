"""Measure application service latency on the frozen pilot subset."""
import hashlib
import json
import platform
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.application import ApplicationConfig, OCRApplication, RESEARCH_CONFIG, decode_image
from src.config import PROCESSED_DATA_DIR, RESULTS_ROOT, PROJECT_ROOT
from src.dataset import ANNOTATION_PATH, load_dataset
from src.ocr import TesseractOCR

SEED = 42
REPETITIONS = 5
PILOT_HASH = 'ccd9ccaddf0eb1b8a05547342fdc53d36b0c10285b408697869d1a30586554c8'
MODEL_HASH = 'db1c0a91208aff00d3cf1ed2c1d23f76419afd5f024688b4f71adc3f2ce4a505'
ANNOTATION_HASH = 'e14a105b08279296f38ae798aa60c084bfa1159ce912ed01cd132d1e8340b198'
PROTOCOL_HASH = '6cda9630729276f783c346038b6881c04c35cb04bdfe6163cc198a6be79854a6'
CONFIGS = {'Baseline': ApplicationConfig(preprocessing='P00_raw', normalization='N00_raw'), 'Research': RESEARCH_CONFIG}
TIMINGS = ['read_ms', 'decode_ms', 'preprocessing_ms', 'ocr_ms', 'normalization_ms', 'service_ms', 'file_to_result_ms']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Checksum mismatch: {path.name}')


def execute(app, path, config, reference):
    start = perf_counter()
    data = path.read_bytes()
    read_end = perf_counter()
    image = decode_image(data)
    decode_end = perf_counter()
    result = app.run(image, config=config, reference=reference)
    end = perf_counter()
    timing = dict(read_ms=(read_end-start)*1000, decode_ms=(decode_end-read_end)*1000,
                  preprocessing_ms=result.preprocessing_ms, ocr_ms=result.ocr_ms,
                  normalization_ms=result.normalization_ms, service_ms=result.total_ms,
                  file_to_result_ms=(end-start)*1000)
    if not all(np.isfinite(v) and v >= 0 for v in timing.values()):
        raise ValueError('Invalid timing measurement')
    return result, timing


def main():
    print('PERSIAN VISION OCR - APPLICATION SERVICE BENCHMARK')
    manifest = PROCESSED_DATA_DIR / 'splits' / 'pilot.csv'
    protocol = PROJECT_ROOT / 'configs' / 'final_experiment.json'
    engine = TesseractOCR()
    model = engine.tessdata_path / 'fas.traineddata'
    guards = {manifest: PILOT_HASH, model: MODEL_HASH, ANNOTATION_PATH: ANNOTATION_HASH, protocol: PROTOCOL_HASH}
    for path, expected in guards.items():
        verify(path, expected)
    engine_version = engine.get_version()
    if engine_version != '5.5.3.20260724':
        raise ValueError(f'Unexpected Tesseract version: {engine_version}')
    pilot = pd.read_csv(manifest, keep_default_na=False)
    if len(pilot) != 100 or not pilot.image_id.is_unique:
        raise ValueError('Unexpected pilot coverage')
    if pilot.background_group.value_counts().to_dict() != {'plain':50,'noisy':40,'texture':10}:
        raise ValueError('Unexpected pilot distribution')
    samples = pilot[['image_id','background_group']].merge(load_dataset()[['image_id','image_path','ground_truth']], on='image_id', validate='one_to_one')
    if len(samples) != 100 or samples.image_path.isna().any():
        raise ValueError('Missing pilot samples')
    app = OCRApplication(engine=engine)
    rng = random.Random(SEED)
    rows = []
    start = perf_counter()
    print('Integrity checks: PASSED')
    for i, sample in enumerate(samples.sort_values('image_id').itertuples(index=False), 1):
        path = Path(sample.image_path)
        original_hash = digest(path)
        configs = list(CONFIGS.items())
        rng.shuffle(configs)
        for name, config in configs:
            warm, _ = execute(app, path, config, sample.ground_truth)
            for repetition in range(1, REPETITIONS+1):
                result, timings = execute(app, path, config, sample.ground_truth)
                consistent = (result.raw_text == warm.raw_text and result.normalized_text == warm.normalized_text and result.raw_metrics == warm.raw_metrics and result.normalized_metrics == warm.normalized_metrics)
                if not consistent:
                    raise RuntimeError(f'Prediction inconsistency: image {sample.image_id}, {name}')
                rows.append(dict(image_id=int(sample.image_id), background_group=sample.background_group,
                                 condition=name, repetition=repetition, prediction_consistent=consistent,
                                 empty_prediction=result.is_empty, **timings))
        verify(path, original_hash)
        if i % 10 == 0:
            print(f'Completed {i}/100 images', flush=True)
    elapsed = perf_counter()-start
    for path, expected in guards.items():
        verify(path, expected)
    df = pd.DataFrame(rows)
    if len(df) != 1000 or df.duplicated(['image_id','condition','repetition']).any():
        raise ValueError('Invalid observation coverage')
    if not df.groupby(['image_id','condition']).size().eq(REPETITIONS).all():
        raise ValueError('Invalid repetitions')
    if df.groupby('condition').image_id.nunique().to_dict() != {'Baseline':100,'Research':100}:
        raise ValueError('Invalid condition coverage')
    summaries = []
    for name, group in df.groupby('condition'):
        for metric in TIMINGS:
            values = group[metric]
            summaries.append(dict(condition=name, metric=metric, observations=len(values), mean_ms=values.mean(), median_ms=values.median(), std_ms=values.std(ddof=1), p95_ms=values.quantile(.95)))
    summary = pd.DataFrame(summaries)
    # Per-image medians preserve the paired sampling unit for descriptive comparison.
    paired = df.groupby(['image_id','condition'])[TIMINGS].median().unstack('condition')
    differences = pd.DataFrame({'image_id':paired.index})
    for metric in TIMINGS:
        differences[metric+'_research_minus_baseline'] = (paired[metric]['Research']-paired[metric]['Baseline']).to_numpy()
    stats = RESULTS_ROOT / 'statistics' / 'application_benchmark'
    figures = RESULTS_ROOT / 'figures' / 'application_benchmark'
    stats.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    df.to_csv(stats/'application_benchmark_results.csv', index=False)
    summary.to_csv(stats/'application_benchmark_summary.csv', index=False)
    differences.to_csv(stats/'application_benchmark_paired_differences.csv', index=False)
    plot_metrics = ['decode_ms','preprocessing_ms','ocr_ms','normalization_ms','service_ms','file_to_result_ms']
    plot = summary.pivot(index='metric',columns='condition',values='median_ms').loc[plot_metrics,['Baseline','Research']]
    ax = plot.plot.bar(figsize=(11,5), rot=25)
    ax.set_ylabel('Median latency (ms)')
    ax.set_title('Pilot application service benchmark (100 images)')
    ax.figure.tight_layout()
    ax.figure.savefig(figures/'application_benchmark_latency.png',dpi=180)
    plt.close(ax.figure)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.boxplot([df.loc[df.condition==n,'service_ms'] for n in CONFIGS])
    ax.set_xticks([1,2], list(CONFIGS))
    ax.set_ylabel('Service latency (ms)')
    ax.set_title('Timed executions (500 per configuration)')
    fig.tight_layout()
    fig.savefig(figures/'application_benchmark_distribution.png',dpi=180)
    plt.close(fig)
    report = dict(status='completed', images=100, timed_executions=1000, warmup_executions=200,
                  seed=SEED, repetitions=REPETITIONS, reference_evaluation=True,
                  elapsed_seconds=elapsed, engine_version=engine_version,
                  environment=dict(python=platform.python_version(), platform=platform.platform(), packages={p:version(p) for p in ['numpy','pandas','pillow','pytesseract','streamlit','jiwer','matplotlib']}),
                  configurations={n:asdict(c) for n,c in CONFIGS.items()},
                  verified_inputs={p.name:h for p,h in guards.items()},
                  source_sha256={str(p.relative_to(PROJECT_ROOT)):digest(p) for p in [Path(__file__).resolve(), PROJECT_ROOT/'src'/'application.py',PROJECT_ROOT/'src'/'ocr.py',PROJECT_ROOT/'requirements.txt']},
                  prediction_consistency='1000/1000 compared with warm-up',
                  empty_images_by_condition=df.groupby('condition').apply(lambda g:int(g.loc[g.empty_prediction,'image_id'].nunique())).to_dict(),
                  scope='Warm repeated local service calls with reference evaluation; includes file reading and decoding in file_to_result_ms only; excludes engine construction, browser, upload and export.',
                  output_sha256={p.name:digest(p) for p in [stats/'application_benchmark_results.csv',stats/'application_benchmark_summary.csv',stats/'application_benchmark_paired_differences.csv',figures/'application_benchmark_latency.png',figures/'application_benchmark_distribution.png']})
    (stats/'application_benchmark_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('Prediction consistency: 1000/1000')
    print('Source preservation: PASSED')
    print(f'Elapsed: {elapsed:.2f} seconds')
    print('Statistics:',stats)
    print('Figures:',figures)
    print('APPLICATION BENCHMARK COMPLETED')


if __name__ == '__main__':
    main()
