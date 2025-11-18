# SmartFace

This is a facial expression recognition application for therapists.

## Setup

1.  Install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```

2.  Install ffmpeg. This is required for saving videos.

    -   **Linux (Arch):**
        ```bash
        sudo pacman -S ffmpeg
        ```
    -   **Windows (using Chocolatey):**
        ```bash
        choco install ffmpeg
        ```
    -   **macOS (using Homebrew):**
        ```bash
        brew install ffmpeg
        ```

## Running the application

```bash
python3 app/main.py
```
