name: Music Bluesky Bot

on:
  schedule:
    # 1. Rilisan terbaru (cek setiap jam; otomatis berhenti jika sudah 10/hari)
    - cron: "0 * * * *"
    # 2. Bedah lagu (setiap hari jam 10.00 WIB = 03.00 UTC)
    - cron: "0 3 * * *"
    # 3. Bedah penyanyi (setiap hari jam 16.00 WIB = 09.00 UTC)
    - cron: "0 9 * * *"
    # 4. Tangga lagu 1-10 (setiap Minggu jam 21.00 WIB = 14.00 UTC)
    - cron: "0 14 * * 0"

  workflow_dispatch:
    inputs:
      mode:
        description: "Pilih mode yang ingin dijalankan manual"
        required: true
        type: choice
        options:
          - new_release
          - bedah_lagu
          - bedah_artis
          - top_chart

permissions:
  contents: write

jobs:
  run-bot:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: |
          pip install --upgrade pip
          pip install requests atproto google-genai

      - name: Determine bot mode
        id: select_mode
        run: |
          if [ "${{ github.event_name }}" = "workflow_dispatch" ]; then
            echo "mode=${{ github.event.inputs.mode }}" >> "$GITHUB_OUTPUT"
          elif [ "${{ github.event.schedule }}" = "0 3 * * *" ]; then
            echo "mode=bedah_lagu" >> "$GITHUB_OUTPUT"
          elif [ "${{ github.event.schedule }}" = "0 9 * * *" ]; then
            echo "mode=bedah_artis" >> "$GITHUB_OUTPUT"
          elif [ "${{ github.event.schedule }}" = "0 14 * * 0" ]; then
            echo "mode=top_chart" >> "$GITHUB_OUTPUT"
          else
            echo "mode=new_release" >> "$GITHUB_OUTPUT"
          fi

      - name: Run bot.py
        env:
          BSKY_HANDLE: ${{ secrets.BSKY_HANDLE }}
          BSKY_PASSWORD: ${{ secrets.BSKY_PASSWORD }}
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          MISTRAL_API_KEY: ${{ secrets.MISTRAL_API_KEY }}
          SPOTIFY_CLIENT_ID: ${{ secrets.SPOTIFY_CLIENT_ID }}
          SPOTIFY_CLIENT_SECRET: ${{ secrets.SPOTIFY_CLIENT_SECRET }}
        run: python -u bot.py "${{ steps.select_mode.outputs.mode }}"

      - name: Commit updated state.json
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          if [ -f data/state.json ]; then
            git add data/state.json
            git diff --cached --quiet || (git commit -m "chore: update state.json [skip ci]" && git push)
          fi
