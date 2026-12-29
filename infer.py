import zipfile
from pathlib import Path

import hydra
import torch
import torchaudio

from convert import BeatmapConverter
from models import ControlModel, OsuModel, OsuModelNpPred
from utils import index_to_combination

MODEL_CLASSES = {
    'default': OsuModel,
    'control': ControlModel,
    'np_pred': OsuModelNpPred,
}


def build_beatmap_lines(out, beat_length, offset):
    """Decode model tokens (4^4 key combinations per 10ms step) into .osu hit object lines."""
    beatmap = []
    for i, token in enumerate(out):
        token = int(token.item())
        if token > 0:
            keys = index_to_combination(token, 4)
            beatmap.append((i * 10, keys))

    beatmap_str_list = []
    long = [False, False, False, False]
    long_start = [[] for _ in range(4)]
    long_end = [[] for _ in range(4)]

    for time, keys in beatmap:
        for key, token in enumerate(keys):
            if token <= 0:
                continue
            xpos = 64 + key * 128
            if token == 2:
                long_start[key].append(len(beatmap_str_list))
                beatmap_str_list.append(f'{xpos},192,{time},128,2,')
                long[key] = True
            elif token == 3 and long[key]:
                long_end[key].append(time)
                long[key] = False
            else:
                beatmap_str_list.append(f'{xpos},192,{time},1,0,0:0:0:0:')

    for key in range(4):
        for i, line_num in enumerate(long_start[key]):
            if len(long_end[key]) <= i:
                print(f'\nWarning: Long note start / end mismatch on key {key}. Converting to normal note.')
                split = beatmap_str_list[line_num].split(',')
                beatmap_str_list[line_num] = f'{split[0]},{split[1]},{split[2]},1,0,0:0:0:0:'
                continue
            endtime = long_end[key][i]
            beatmap_str_list[line_num] = f'{beatmap_str_list[line_num]}{endtime}:0:0:0:0:'

    return beatmap_str_list


@hydra.main(version_base=None, config_path='.', config_name='inference_config')
def main(config):
    if config.model not in MODEL_CLASSES:
        raise ValueError(f'Unknown model "{config.model}". Choose from {list(MODEL_CLASSES)}')

    if config.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = config.device
    print(f'Device: {device}')

    model = MODEL_CLASSES[config.model](config.hyperparams)
    ckpt_path = Path(config.checkpoint)
    print(f'Loading checkpoint {ckpt_path}...')
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    beat_length = 60000.0 / float(config.bpm)
    audio_fn = Path(config.audio_fn).expanduser().resolve()
    if not audio_fn.exists():
        raise FileNotFoundError(f'Audio file not found: {audio_fn}')

    print(f'Converting {audio_fn.name} (BPM={config.bpm}, offset={config.offset}ms, difficulty={config.difficulty})...')
    y, sr = torchaudio.load(audio_fn)
    y = y.mean(dim=0)
    if sr != 44100:
        y = torchaudio.functional.resample(y, sr, 44100)

    converter = BeatmapConverter(None, None, None, None)
    specs, beat_phase, beat_num = converter.convert_audio(y, config.offset, beat_length)

    T = specs.shape[1]
    specs = specs.unsqueeze(0).to(device)
    beat_phase = beat_phase.unsqueeze(0).to(device)
    beat_num = beat_num.unsqueeze(0).to(device)
    diff = torch.full((1, T, 1), float(config.difficulty), device=device)

    print('Generating beatmap...')
    with torch.inference_mode():
        out = model.infer(specs, beat_phase, beat_num, diff).squeeze(0).cpu()
    print('Done.')

    beatmap_str_list = build_beatmap_lines(out, beat_length, config.offset)

    # Write .osu and package directly into .osz without touching working-dir audio files
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    title = str(config.output_title)
    version = str(config.output_version)

    osu_name = f'AutoOsu - {title} [{version}].osu'
    bg_arcname = 'autoosu-background.png'
    zip_name = f'AutoOsu - {title} - {version}.osz'
    zip_path = output_dir / zip_name

    osu_content = '\n'.join([
        'osu file format v14',
        '',
        '[General]',
        f'AudioFilename: {audio_fn.name}',
        'AudioLeadIn: 0',
        'PreviewTime: -1',
        'Countdown: 0',
        'SampleSet: Normal',
        'StackLeniency: 0.7',
        'Mode: 3',
        'LetterboxInBreaks: 0',
        'SpecialStyle: 0',
        'WidescreenStoryboard: 1',
        '',
        '[Editor]',
        'DistanceSpacing: 0.8',
        'BeatDivisor: 1',
        'GridSize: 32',
        'TimelineZoom: 1',
        '',
        '[Metadata]',
        f'Title:{title}',
        f'TitleUnicode:{title}',
        f'Artist:{config.output_artist}',
        f'ArtistUnicode:{config.output_artist}',
        'Creator:AutoOsu',
        f'Version:{version}',
        'Source:',
        'Tags:AutoOsu',
        'BeatmapID:0',
        'BeatmapSetID:-1',
        '',
        '[Difficulty]',
        'HPDrainRate:5',
        'CircleSize:4',
        'OverallDifficulty:5',
        'ApproachRate:5',
        'SliderMultiplier:1.4',
        'SliderTickRate:1',
        '',
        '[Events]',
        '//Background and Video events',
        f'0,0,"{bg_arcname}",0,0',
        '//Break Periods',
        '',
        '[TimingPoints]',
        f'{config.offset},{beat_length},4,2,1,40,1,0',
        '',
        '[HitObjects]',
        *beatmap_str_list,
        '',
    ])

    bg_fn = Path(__file__).resolve().parent / 'resources' / 'autoosu-background.png'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(osu_name, osu_content)
        zipf.write(audio_fn, arcname=audio_fn.name)
        zipf.write(bg_fn, arcname=bg_arcname)

    print(f'Generated {len(beatmap_str_list)} hit objects (onset frames: {int((out > 0).sum())}).')
    print(f'Saved to {zip_path.resolve()}')


if __name__ == '__main__':
    main()
