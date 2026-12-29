"""Lightweight CLI option declarations; shared flags retain historical defaults."""
from mlx.core.cli_options import CliOption, boolean_value

OPTIONS = (
    CliOption(('--no-replay',), {
        'action': 'store_false', 'dest': 'replay', 'default': True,
        'help': 'Skip replay export during tracking and benchmarking.',
    }),
    CliOption(('--replay-fps',), {'type': float, 'default': 30.0, 'help': 'Playback FPS for export-replay.'}),
    CliOption(('--replay-width',), {'type': int, 'help': 'Canvas width for export-replay.'}),
    CliOption(('--replay-height',), {'type': int, 'help': 'Canvas height for export-replay.'}),
    CliOption(('--evaluation-mode',), {
        'choices': ('class-agnostic', 'class-aware'), 'default': 'class-agnostic',
        'help': 'Tracking evaluation matching policy; class-aware requires labeled JSONL ground truth.',
    }),
    CliOption(('--ground-truth-format',), {
        'choices': ('mot', 'mlx-jsonl'), 'default': None,
        'help': 'Annotation format; defaults to mot for runs, or the sequence manifest for benchmarks.',
    }),
    CliOption(('--class-map',), {
        'default': None, 'help': 'JSON mapping of ground-truth class IDs to detector IDs (class-aware only).',
    }),
    CliOption(('--frame-count',), {
        'type': int, 'default': None, 'help': 'Total evaluated frames, required for track --action evaluate.',
    }),
    CliOption(('--tracker',), {
        'default': 'bytetrack',
        'help': 'Tracking algorithm alias or external package.module:ClassName.',
    }),
    CliOption(('--real-time-results',), {
        'type': boolean_value,
        'nargs': '?',
        'const': True,
        'default': True,
    }),
    CliOption(('--no-real-time-results',), {
        'action': 'store_false',
        'dest': 'real_time_results',
    }),
    CliOption(('--tracker-config',), {
        'default': None,
        'dest': 'tracker_config',
        'help': 'Optional JSON object file passed as keyword arguments to the tracker constructor.',
    }),
    CliOption(('--tracking-jsonl',), {
        'default': None,
        'dest': 'tracking_jsonl',
        'help': 'Class-aware tracks.jsonl input for track --action export-mot, export-replay or evaluate.',
    }),
    CliOption(('--ground-truth', '--gt-file'), {
        'default': None,
        'dest': 'ground_truth',
        'help': 'Ground-truth annotations; select their format with --ground-truth-format.',
    }),
    CliOption(('--track-class-id',), {
        'action': 'append',
        'type': int,
        'default': None,
        'dest': 'track_class_ids',
        'help': 'Repeatable detector class ID included in tracking; all classes are used by default.',
    }),
    CliOption(('--benchmark-iou',), {
        'type': float,
        'default': 0.5,
        'dest': 'benchmark_iou',
        'help': 'Minimum box IoU used for MOT benchmark matching.',
    }),
)
