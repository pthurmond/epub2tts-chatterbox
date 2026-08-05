> epub2tts-chatterbox is a free and open source python app to easily create a full-featured audiobook from an epub or text file using realistic voice-cloning text-to-speech by [Chatterbox](https://github.com/resemble-ai/chatterbox). CUDA compatible GPU is required, or Apple silicon.

## 🚀 Features

- [x] Creates standard format M4B audiobook file
- [x] Automatic chapter break detection
- [x] Embeds cover art if specified
- [x] Resumes where it left off if interrupted
- [x] NOTE: epub file must be DRM-free


## 📖 Usage
<details>
<summary> Usage instructions</summary>

*NOTE:* If you want to specify where NLTK tokenizer will be stored (about 50mb), use an environment variable: `export NLTK_DATA="your/path/to/nltk_data"`

## Running the command

Activating the virtual environment does not tie you to a directory - it only adds the
environment's `bin/` to your `PATH`. So activate once, then work wherever the book is:

```
source ~/path/to/epub2tts-chatterbox/.venv/bin/activate
cd ~/audiobooks/mybook
epub2tts-chatterbox mybook.txt --cover cover.png --sample ~/audiobooks/voices/narrator.wav
```

You can skip activation entirely by calling the command by its full path. The console
script hard-codes its own interpreter, so it always uses the right Python and packages:

```
cd ~/audiobooks/mybook
~/path/to/epub2tts-chatterbox/.venv/bin/epub2tts-chatterbox mybook.txt --cover cover.png --sample ~/audiobooks/voices/narrator.wav
```

Or add an alias to `~/.zshrc` (or `~/.bashrc`):

```
alias e2tts="~/path/to/epub2tts-chatterbox/.venv/bin/epub2tts-chatterbox"
```

**Run each book from its own empty directory.** The working directory is where all the
intermediate files go - `part1.flac`, `pgraphs0.flac`, `sntnc0.wav`, `.backend` - and
it is what makes a run resumable. Running two books from the same directory mixes their
audio together, and running from the repository checkout scatters scratch files through
your working copy.

## FIRST - extract epub contents to text and cover image to png:
1. `epub2tts-chatterbox mybook.epub`
2. **edit mybook.txt**, replacing `# Part 1` etc with desired chapter names, and removing front matter like table of contents and anything else you do not want read. **Note:** First two lines can be Title: and Author: to use that in audiobook metadata.

## Read text to audiobook:

* `epub2tts-chatterbox mybook.txt --cover mybook.png --sample <speaker sample>`
* Specify a speaking sample with `--sample <speaker>`. See [Voice samples](#voice-samples) below for what makes a good one.

## Voice samples

**Length.** 20-60 seconds. Chatterbox uses the first ~10 seconds for the decoder
reference and the first ~6 for the conditioning tokens; anything beyond that only
refines an averaged speaker embedding. The opening seconds matter far more than the
total length, so trim silence or throat-clearing from the start.

**Content.** Have the speaker read prose in a narration voice rather than talk
conversationally. The clone imitates the delivery in the clip, so an animated or
character-voiced sample gives you that across the entire audiobook.

**Quality.** Clean audio, no music, no background noise, no second speaker, consistent
distance from the microphone. This matters more than any setting.

**Formats.** Anything libsndfile reads: WAV, FLAC, MP3, OGG, AIFF, CAF, AU and more.
WAV or FLAC avoid a lossy generation, though everything is resampled to 24 kHz anyway.
M4A/AAC and Opus are not supported - convert those first.

Trimming and normalising, if needed:

```
ffmpeg -ss 00:00:02 -i raw.mp3 -t 40 -ac 1 -ar 24000 -af loudnorm sample.wav
```

**One voice per book.** Resuming with a different `--sample` leaves already-rendered
chapters in the original voice and continues in the new one, giving a book that
changes narrator partway through. Decide before starting, and use a fresh working
directory for each book.

**Use a voice you have the right to clone** - your own, someone who has agreed to it,
or a public-domain or licensed recording.


## All options
* `-h, --help` - show this help message and exit
* `--sample SampleAudioFile` - Speaker sample to use (example: george.wav)
* `--cover image.[jpg|png]` - Image to use for cover
* `--notitles` - Do not read chapter titles when creating audiobook
* `--backend [torch|mlx]` - TTS backend to use (see below)
* `--naming [auto|toc|heading|class|fallback]` - How chapter names are chosen during epub export
* `--exaggeration N` - Exaggeration factor for voice cloning (default: 0.7)
* `--cfg_weight N` - CFG weight for voice cloning (default: 0.4)

## Backends

Chatterbox is available both as the reference PyTorch implementation and as an
[MLX](https://github.com/Blaizzy/mlx-audio) port for Apple Silicon. Either can be
selected with `--backend`.

| | `torch` | `mlx` |
|---|---|---|
| runs on | CUDA, Apple Silicon, CPU | Apple Silicon only |
| speed | baseline | ~30% faster |
| precision | full | fp16 only |
| audio | reference quality | slightly quicker delivery, faint background artifacts |

**Default:** `mlx` on Apple Silicon when `mlx-audio` is installed, otherwise `torch`.
Everywhere else, `torch`. Pass `--backend torch` to force the reference
implementation.

Measured on an M4 Pro, identical text and reference clip: 3.62s vs 5.21s median per
chunk, and 0.5s vs ~8.5s to load the model.

**The two cannot be mixed within one audiobook** — they produce different audio, so
chapters would not match. The backend used is recorded in the working directory and a
resume that switches is refused. To change backend, delete the existing `part*.flac`
files and start over.

To use the MLX backend:

```
pip install mlx-audio
```

## Deactivate virtual environment
`deactivate`
</details>

## 🐞 Reporting bugs
<details>
<summary>How to report bugs/issues</summary>

Thank you in advance for reporting any bugs/issues you encounter! If you are having issues, first please [search existing issues](https://github.com/aedocw/epub2tts-chatterbox/issues) to see if anyone else has run into something similar previously.

If you've found something new, please open an issue and be sure to include:
1. The full command you executed
2. The platform (Linux, Windows, OSX, Docker)
3. Your Python version if not using Docker

</details>

## 🗒️ Release notes
<details>
<summary>Release notes </summary>

* Added `--backend` to select between the PyTorch and MLX implementations, defaulting to MLX on Apple Silicon
* Fixed chapter markers being shifted by one when a `#` heading had no content under it
* Chapter files are no longer deleted when ffmpeg fails, so an interrupted run can still resume
* A sentence that cannot be generated now raises instead of exiting with status 0
* Released the MPS allocator between sentences, which previously grew until the OS killed long runs
* 20250224: Changed to read individual sentences rather than entire paragraph, for reading speed consistency
* 20250221: Added `--notitles` option
* 20250216: Initial release

</details>

## 📦 Install

Required Python version is 3.12.

*NOTE:* If you want to specify where NLTK tokenizer will be stored (about 50mb), use an environment variable: `export NLTK_DATA="your/path/to/nltk_data"`

<details>
<summary>MAC INSTALLATION</summary>

This installation requires Python < 3.12 and [Homebrew](https://brew.sh/) (I use homebrew to install espeak, [pyenv](https://stackoverflow.com/questions/36968425/how-can-i-install-multiple-versions-of-python-on-latest-os-x-and-use-them-in-par) and ffmpeg).

```
#install dependencies
brew install mecab espeak pyenv ffmpeg
#install epub2tts-chatterbox
git clone https://github.com/aedocw/epub2tts-chatterbox
cd epub2tts-chatterbox
pyenv install 3.11
pyenv local 3.11
#OPTIONAL - install this in a virtual environment
python -m venv .venv && source .venv/bin/activate
pip install .
#OPTIONAL - the MLX backend, ~30% faster on Apple Silicon (see Backends above)
pip install mlx-audio
```

Installing `mlx-audio` makes `mlx` the default backend on Apple Silicon. Without it,
everything works as before on `torch`.
</details>

<details>
<summary>LINUX INSTALLATION</summary>

These instructions are for Ubuntu 24.04.1 LTS and 22.04  (20.04 showed some dependency issues), but should work (with appropriate package installer mods) for just about any distro. Ensure you have `ffmpeg` installed before use.

```
#install dependencies
sudo apt install espeak-ng ffmpeg python3-venv
#clone the repo
git clone https://github.com/aedocw/epub2tts-chatterbox
cd epub2tts-chatterbox
#OPTIONAL - install this in a virtual environment
python3 -m venv .venv && source .venv/bin/activate
pip install .
```

</details>

<details>
<summary>WINDOWS INSTALLATION</summary>

Running epub2tts-chatterbox in WSL2 with Ubuntu 22 is the easiest approach, but these steps should work for running directly in windows.

(TBD)

</details>


## Updating

<details>
<summary>UPDATING YOUR INSTALLATION</summary>

1. cd to repo directory
2. `git pull`
3. Activate virtual environment you installed epub2tts in if you installed in a virtual environment using "source .venv/bin/activate"
4. `pip install . --upgrade`
</details>


## Author

👤 **Christopher Aedo**

- Website: [aedo.dev](https://aedo.dev)
- GitHub: [@aedocw](https://github.com/aedocw)
- LinkedIn: [@aedo](https://linkedin.com/in/aedo)

👥 **Contributors**

[![Contributors](https://contrib.rocks/image?repo=aedocw/epub2tts-chatterbox)](https://github.com/aedocw/epub2tts-chatterbox/graphs/contributors)

## 🤝 Contributing

Contributions, issues and feature requests are welcome!\
Feel free to check the [issues page](https://github.com/aedocw/epub2tts-chatterbox/issues) or [discussions page](https://github.com/aedocw/epub2tts-chatterbox/discussions).

## Show your support

Give a ⭐️ if this project helped you!
