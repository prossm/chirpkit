"""
ChirpKit Model Downloader

Downloads pre-trained models on first use from GitHub releases.
Models are cached in ~/.chirpkit/models/ for subsequent use.
"""

import hashlib
import os
import urllib.request
import urllib.error
from pathlib import Path
import json
import zipfile
import tempfile
import shutil
import subprocess

from .utils import get_chirpkit_logger

logger = get_chirpkit_logger(__name__)


def get_default_cache_dir():
    """
    Get the default cache directory for ChirpKit models.

    Respects environment variables for custom cache locations:
    - CHIRPKIT_MODEL_DIR: Primary override for model storage location
    - CHIRPKIT_HOME: Secondary override (models stored in {CHIRPKIT_HOME}/models)

    If no environment variables are set, defaults to ~/.chirpkit/models

    Returns:
        Path: Directory where models should be stored

    Examples:
        # Use default location
        >>> get_default_cache_dir()
        PosixPath('/Users/username/.chirpkit/models')

        # With environment variable
        >>> os.environ['CHIRPKIT_MODEL_DIR'] = '/models/chirpkit'
        >>> get_default_cache_dir()
        PosixPath('/models/chirpkit')
    """
    # Environment variable takes precedence
    if env_dir := os.environ.get('CHIRPKIT_MODEL_DIR'):
        return Path(env_dir)

    # Secondary: CHIRPKIT_HOME/models
    if chirpkit_home := os.environ.get('CHIRPKIT_HOME'):
        return Path(chirpkit_home) / 'models'

    # Fallback to home directory
    return Path.home() / '.chirpkit' / 'models'


# The commit whose Git LFS copies back up the release downloads. A commit can't be changed after
# the fact, so what it holds is as trustworthy as the checksums below.
REPO_URL = 'https://github.com/prossm/chirpkit.git'
REPO_COMMIT = '1fe072c9a57d6a3f073483689215adfeb8c028ba'


def checkout_model(model_name):
    """
    The copy of a model inside the git checkout this code runs from, if there is a complete one.

    Only this code's own checkout counts, never the current folder: model files can run code when
    they are loaded, so a folder ChirpKit merely happens to be run in must not supply them.

    Returns:
        Path or None: The model directory; None if not in a checkout, or its files aren't there
        (Perch weights aren't in git, and Git LFS leaves small text stand-ins until 'git lfs pull')
    """
    folder = Path(__file__).resolve().parents[2] / 'models' / ModelDownloader.FOLDERS[model_name]
    for name in ModelDownloader.MODELS[model_name]['files']:
        if name in ('LICENSE', 'NOTICE'):
            continue
        if not (folder / name).is_file():
            return None
        with open(folder / name, 'rb') as f:
            if f.read(23) == b'version https://git-lfs':
                return None
    return folder


class ModelDownloader:
    """Download ChirpKit models on first use"""

    # Where each model lives inside the models directory
    FOLDERS = {
        'chirpkit-ensemble': 'trained/chirpkit-ensemble',
        'chirpkit-perch-ensemble': 'trained/chirpkit-perch-ensemble',
        'perch-v2': 'perch-v2',
        'birdnet': 'birdnet',
    }

    # Model download URLs (GitHub Releases)
    # Each download must match its SHA-256, or it isn't unpacked. Publishing a new file means adding
    # its new checksum here.
    MODELS = {
        'chirpkit-ensemble': {
            'url': 'https://github.com/prossm/chirpkit/releases/download/v0.2.0/chirpkit-ensemble.zip',
            'sha256': 'fad53cba761eefedff472d2f8ce0e3b28d691f8f8935a1a99300e9a9ea24771c',
            'size_mb': 19,
            'description': 'ChirpKit ensemble model v6.0 - 7-model ensemble (79.7% accuracy)',
            'files': [
                'ensemble_model_1.pth',
                'ensemble_model_2.pth',
                'ensemble_model_3.pth',
                'ensemble_model_4.pth',
                'ensemble_model_5.pth',
                'ensemble_model_6.pth',
                'ensemble_model_7.pth',
                'ensemble_info.json',
                'label_encoder.joblib'
            ]
        },
        'chirpkit-perch-ensemble': {
            'url': 'https://github.com/prossm/chirpkit/releases/download/v0.3.0/chirpkit-perch-ensemble.zip',
            'sha256': 'c873162dc199932f5de7a9ce76b4d64ee44316b25f65e63cb5f644b0ed94c9bc',
            'description': 'ChirpKit 7-model ensemble on Perch 2.0 embeddings (model 7.0, 252 species)',
            'files': ['ensemble_info.json', 'classes.json'] + [f'ensemble_model_{i}.pth' for i in range(1, 8)],
        },
        'perch-v2': {
            'url': 'https://github.com/prossm/chirpkit/releases/download/v0.3.0/perch-v2-encoder.zip',
            'sha256': 'eb7a242ca64d49d99e046915b36bde6294513e1c8f18ecc3d3aa9ab117491a0a',
            'description': 'Perch 2.0 encoder (Google, Apache 2.0) in PyTorch format, embeddings only',
            'files': ['encoder.safetensors', 'labels.csv', 'LICENSE', 'NOTICE'],
        },
        'birdnet': {
            'url': 'https://github.com/prossm/chirpkit/releases/download/v0.2.0/birdnet-models.zip',
            'sha256': '79cd5c58bc1d6822d79f3cd423423181cee47df9a5fc2f4b5543738c96f0b1fe',
            # This zip has no folder inside, and no labels, which come from the repository.
            'has_folder': False,
            'extra_files': {
                'BirdNET_GLOBAL_6K_V2.4_Labels.txt': (
                    f'https://raw.githubusercontent.com/prossm/chirpkit/{REPO_COMMIT}/models/birdnet/BirdNET_GLOBAL_6K_V2.4_Labels.txt',
                    '7399780d6743a806d79857f3dea16d8be2ecbd44b745f7e378555bdb7742e685'),
            },
            'size_mb': 25,
            'description': 'BirdNET v2.4 embedding extractor',
            'files': [
                'BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite',
                'BirdNET_GLOBAL_6K_V2.4_Labels.txt'
            ]
        }
    }

    @staticmethod
    def get_models_dir(cache_dir=None):
        """
        Get the directory where models should be stored.

        Args:
            cache_dir: Optional custom cache directory path. If not provided,
                      uses get_default_cache_dir() which respects environment variables.

        Returns:
            Path: Directory where models are stored
        """
        # Use explicit cache_dir if provided
        if cache_dir is not None:
            cache_path = Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
            return cache_path

        # Use environment-aware cache directory
        home_dir = get_default_cache_dir()
        home_dir.mkdir(parents=True, exist_ok=True)
        return home_dir

    @staticmethod
    def check_model_exists(model_name, cache_dir=None):
        """
        Check if a model is already downloaded.

        Args:
            model_name: Name of the model to check
            cache_dir: Optional custom cache directory

        Returns:
            bool: True if model exists, False otherwise
        """
        model_dir = ModelDownloader.get_models_dir(cache_dir)

        if model_name == 'chirpkit-ensemble':
            ensemble_dir = model_dir / "trained" / "chirpkit-ensemble"
            ensemble_info = ensemble_dir / "ensemble_info.json"
            return ensemble_info.exists()
        elif model_name == 'birdnet':
            birdnet_dir = model_dir / "birdnet"
            tflite_model = birdnet_dir / "BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite"
            return tflite_model.exists()
        elif model_name == 'chirpkit-perch-ensemble':
            return (model_dir / "trained" / "chirpkit-perch-ensemble" / "ensemble_info.json").exists()
        elif model_name == 'perch-v2':
            return (model_dir / "perch-v2" / "encoder.safetensors").exists()

        return False

    @staticmethod
    def get_model_path(model_name, cache_dir=None):
        """
        Get the path to a model directory.

        Args:
            model_name: Name of the model
            cache_dir: Optional custom cache directory

        Returns:
            Path: Path to the model directory

        Raises:
            ValueError: If model name is unknown
        """
        if model_name not in ModelDownloader.FOLDERS:
            raise ValueError(f"Unknown model: {model_name}")
        return ModelDownloader.get_models_dir(cache_dir) / ModelDownloader.FOLDERS[model_name]

    @staticmethod
    def _fetch(url, sha256, target):
        """Download a file, and refuse it if it isn't exactly the one that was published"""
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 / total_size) if total_size > 0 else 0
            print(f"\r   Progress: {percent:.1f}%", end='', flush=True)

        urllib.request.urlretrieve(url, target, show_progress)
        print()  # New line after progress

        digest = hashlib.sha256()
        with open(target, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != sha256:
            raise ValueError(f"{url} isn't the file that was published (its checksum differs), so it wasn't used")

    @staticmethod
    def _download_from_github_release(model_name, model_info, model_path):
        """Download model from GitHub release (primary method)"""
        logger.info(f"📥 Downloading {model_info['description']}...")
        if 'size_mb' in model_info:
            logger.info(f"   Size: ~{model_info['size_mb']}MB (one-time download)")
        logger.info(f"   Source: GitHub Release")
        logger.info(f"   URL: {model_info['url']}")

        with tempfile.TemporaryDirectory() as tmpdir:
            archive = Path(tmpdir) / 'model.zip'
            ModelDownloader._fetch(model_info['url'], model_info['sha256'], archive)
            extra = {name: Path(tmpdir) / name for name in model_info.get('extra_files', {})}
            for name, path in extra.items():
                ModelDownloader._fetch(*model_info['extra_files'][name], path)

            # Extract
            print(f"📦 Extracting to {model_path}...")
            model_path.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zip_ref:
                zip_ref.extractall(model_path.parent if model_info.get('has_folder', True) else model_path)
            for name, path in extra.items():
                shutil.copyfile(path, model_path / name)

        # Verify all expected files are present
        missing_files = []
        for file_name in model_info['files']:
            if not (model_path / file_name).exists():
                missing_files.append(file_name)

        if missing_files:
            raise FileNotFoundError(f"Missing files after extraction: {missing_files}")

        print(f"✅ {model_name} downloaded successfully!")
        return model_path

    @staticmethod
    def _download_via_git_lfs(model_name, model_path):
        """Fallback: Clone repository with LFS and copy models"""
        if model_name not in ('birdnet', 'chirpkit-ensemble'):
            raise RuntimeError(f"{model_name} is only published as a GitHub release, not in Git LFS")
        print(f"📥 Fallback: Cloning ChirpKit repository with Git LFS...")
        print(f"   This may take a few minutes...")

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                def git(*args):
                    subprocess.run(['git', *args], cwd=tmpdir, check=True, capture_output=True, text=True,
                                   env={**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'})

                print("   Cloning repository...")
                git('init', '--quiet')
                git('remote', 'add', 'origin', REPO_URL)
                git('fetch', '--quiet', '--depth', '1', 'origin', REPO_COMMIT)
                git('checkout', '--quiet', 'FETCH_HEAD')

                # Pull this model's files only
                print("   Pulling LFS files...")
                folder = f'models/{ModelDownloader.FOLDERS[model_name]}'
                git('lfs', 'pull', '--include', f'{folder}/*')

                # Copy models to cache
                model_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(Path(tmpdir) / folder, model_path, dirs_exist_ok=True)

                print(f"✅ {model_name} downloaded via Git LFS!")
                return model_path

            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Git command failed: {e.stderr}")
            except Exception as e:
                raise RuntimeError(f"Git LFS download failed: {e}")

    @staticmethod
    def download_model(model_name, force=False, cache_dir=None):
        """
        Download a specific model if not present.
        Tries multiple download methods with automatic fallback:
        1. GitHub Release (fast, recommended)
        2. Git LFS clone (slower fallback)

        Args:
            model_name: Name of model ('chirpkit-ensemble' or 'birdnet')
            force: Force re-download even if model exists
            cache_dir: Optional custom directory for model storage.
                      If not provided, uses environment variables or default location.

        Returns:
            Path to downloaded model directory

        Environment Variables:
            CHIRPKIT_MODEL_DIR: Override model storage location
            CHIRPKIT_HOME: Alternative override ({CHIRPKIT_HOME}/models)
        """
        if model_name not in ModelDownloader.MODELS:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(ModelDownloader.MODELS.keys())}")

        model_info = ModelDownloader.MODELS[model_name]
        model_path = ModelDownloader.get_model_path(model_name, cache_dir)

        # Check if already downloaded
        if not force and ModelDownloader.check_model_exists(model_name, cache_dir):
            print(f"✅ {model_name} already downloaded at {model_path}")
            return model_path

        # Try download methods in order of preference
        download_methods = [
            {
                'name': 'GitHub Release',
                'func': lambda: ModelDownloader._download_from_github_release(model_name, model_info, model_path)
            },
            {
                'name': 'Git LFS',
                'func': lambda: ModelDownloader._download_via_git_lfs(model_name, model_path)
            }
        ]

        last_error = None
        for method in download_methods:
            try:
                return method['func']()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    logger.warning(f"{method['name']} failed: Model not found (404)")
                    print(f"⚠️  {method['name']} failed: Model not found at URL")
                    last_error = e
                else:
                    logger.warning(f"{method['name']} failed: HTTP {e.code}")
                    print(f"⚠️  {method['name']} failed: HTTP Error {e.code}")
                    last_error = e
            except Exception as e:
                logger.warning(f"{method['name']} failed: {e}")
                print(f"⚠️  {method['name']} failed: {e}")
                last_error = e

            # If this wasn't the last method, try next one
            if method != download_methods[-1]:
                print(f"   Trying next download method...")

        # All methods failed
        print(f"\n❌ All download methods failed for {model_name}")
        print(f"\n💡 Manual installation instructions:")
        print(f"   1. Install Git LFS: https://git-lfs.github.com/")
        print(f"   2. Clone repository:")
        print(f"      git clone https://github.com/prossm/chirpkit.git")
        print(f"      cd chirpkit && git lfs pull")
        print(f"   3. Install in development mode:")
        print(f"      pip install -e .")

        if last_error:
            raise last_error
        else:
            raise RuntimeError(f"Failed to download {model_name}")

    @staticmethod
    def download_model_legacy(model_name, force=False):
        """Old name of download_model(), which it calls, so that every download is checked."""
        return ModelDownloader.download_model(model_name, force=force)

    @staticmethod
    def download_all_models(force=False, cache_dir=None):
        """
        Download the models the chosen backbone needs: the Perch encoder and its ensemble by
        default, or BirdNET and its ensemble when CHIRPKIT_BACKBONE=birdnet.

        Args:
            force: Re-download even if models exist
            cache_dir: Custom directory for model storage (default: uses environment variables or ~/.chirpkit/models)

        Returns:
            bool: True if all models downloaded successfully, False otherwise

        Environment Variables:
            CHIRPKIT_MODEL_DIR: Override model storage location
            CHIRPKIT_HOME: Alternative override ({CHIRPKIT_HOME}/models)

        Examples:
            # Download to default location
            ModelDownloader.download_all_models()

            # Download to custom location
            ModelDownloader.download_all_models(cache_dir='/models/chirpkit')

            # Use environment variable
            os.environ['CHIRPKIT_MODEL_DIR'] = '/models/chirpkit'
            ModelDownloader.download_all_models()
        """
        import os
        perch = os.environ.get("CHIRPKIT_BACKBONE", "").lower() != "birdnet"
        wanted = ('chirpkit-perch-ensemble', 'perch-v2') if perch else ('chirpkit-ensemble', 'birdnet')
        for model_name in wanted:  # only the models the chosen backbone needs
            try:
                ModelDownloader.download_model(model_name, force=force, cache_dir=cache_dir)
            except Exception as e:
                print(f"Failed to download {model_name}: {e}")
                return False
        return True

    @staticmethod
    def list_available_models():
        """List all available models and their download status"""
        print("📋 ChirpKit Models:")
        print("=" * 60)

        for model_name, info in ModelDownloader.MODELS.items():
            is_downloaded = ModelDownloader.check_model_exists(model_name)
            status = "✅ Downloaded" if is_downloaded else "❌ Not downloaded"
            path = ModelDownloader.get_model_path(model_name)

            print(f"\n{model_name}:")
            print(f"  Description: {info['description']}")
            if 'size_mb' in info:
                print(f"  Size: {info['size_mb']}MB")
            print(f"  Status: {status}")
            print(f"  Path: {path}")

        print("\n" + "=" * 60)


if __name__ == "__main__":
    # CLI usage
    import sys

    if len(sys.argv) > 1:
        command = sys.argv[1]

        if command == "list":
            ModelDownloader.list_available_models()
        elif command == "download":
            if len(sys.argv) > 2:
                model_name = sys.argv[2]
                ModelDownloader.download_model(model_name)
            else:
                ModelDownloader.download_all_models()
        elif command == "check":
            ModelDownloader.list_available_models()
        else:
            print("Usage: python model_downloader.py [list|download|check] [model_name]")
    else:
        print("ChirpKit Model Downloader")
        print("=" * 60)
        ModelDownloader.list_available_models()
