# Cymbal Analysis

What note or notes does a cymbal make? What makes one cymbal sound 'bright' and others 'dark' or 'washy'?

Cymbal Analysis is an interactive engineering analysis tool that explores the acoustic characteristics of drumkit cymbals, using audio signal processing and data visualisation to relate what we hear to measurable characteristics of sound.

## How to access

The tool is written in Python using Streamlit and can be accessed here: https://cymbalanalysis-uzfyekmvrxnjshc9ggy8t3.streamlit.app/

Alternatively you can download or clone this repository, install the dependencies using pip install -r requirements.txt and launch the application using streamlit run app.py.

## Exploring cymbal characteristics

The tool analyses recordings in both the time and frequency domains, exploring:

- **Sound decay** – How quickly the sound diminishes after the cymbal is struck.
- **Frequency spectrum** – The distribution and prominence of individual frequencies.
- **Frequency band energy** – How sound energy is distributed across different frequency bands.
- **Spectral characteristics** – Metrics describing the brightness, complexity and spread of frequencies.
- **Frequency evolution** – How prominent frequencies and their energy change over time.

## How to use the tool

Select a cymbal recording from the sidebar. Listen to the recording and explore the accompanying graphs and descriptive statistics.

Compare cymbals of different sizes, weights and types e.g. crash vs ride cymbals. 

Consider whether the measurable differences correspond to the subjective terminology commonly used by drummers, such as bright, dark, dry and washy.

## Analysis methods

The tool uses digital signal processing techniques including Fast Fourier Transforms (FFT), spectral analysis and pitch estimation, alongside K-means clustering.

## Licence

### Source code

The source code is released under the [MIT Licence](LICENSE).

### Audio recordings

All cymbal recordings were made by the author and are licensed under
the [Creative Commons Attribution-NonCommercial 4.0 International
Licence](https://creativecommons.org/licenses/by-nc/4.0/).

The recordings may be shared and adapted for non-commercial purposes,
provided appropriate attribution is given.

Copyright (c) 2026 Piers Walker.
