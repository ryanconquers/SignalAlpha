# 📡 SignalAlpha — Multi Stock Frequency Intelligence

[![Java](https://img.shields.io/badge/Java-17%2B-orange?style=flat-square&logo=java)](https://www.java.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![Finance](https://img.shields.io/badge/Data-Yahoo%20Finance-brightgreen?style=flat-square)](https://finance.yahoo.com/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](LICENSE)

A financial signal processing web application that uses **Fast Fourier Transform (FFT)** to detect hidden market cycles, analyze stock behavior, and measure the impact of geopolitical events on different asset classes.

---

## 📌 Overview

SignalAlpha transforms raw market data into frequency domain intelligence. Unlike standard price charts that only show what happened, SignalAlpha reveals **why** it happened by identifying dominant market cycles, separating signal from noise, and detecting structural shifts caused by events like war.

The application features two core modules:

| Module | Description |
|--------|-------------|
| **Multi Stock Analysis** | Analyze real time stock prices using FFT to detect cycles, trends, and market stability |
| **War Impact Analyzer** | Simulate geopolitical events and measure how they disrupt market frequency patterns |

---

## 🎯 Problem Solved

Traditional stock charts show price movement but hide the underlying patterns. Investors cannot easily answer:

- What is the dominant trading cycle of this stock?
- Is the market driven by signal or random noise?
- How did a war event change market behavior?
- Which assets are most sensitive to geopolitical shocks?

**SignalAlpha answers these questions using FFT based signal processing.**

---

## 🛠️ Technology Stack

| Layer | Technology |
|-------|------------|
| **Frontend & UI** | Streamlit |
| **Data Source** | Yahoo Finance (yfinance) |
| **Signal Processing** | NumPy (FFT, convolution, filtering) |
| **Visualization** | Plotly, Matplotlib |
| **Language** | Python 3.12 |
| **Data Handling** | Pandas |

---

## 📊 Features

### Module 1: Multi Stock Analysis

| Feature | Description |
|---------|-------------|
| Real Stock Data | Live prices from Yahoo Finance for US and Indian stocks |
| Price Charts | Interactive Plotly charts with hover details |
| FFT Spectrum | Frequency domain visualization showing dominant cycles |
| Cycle Detection | Identifies dominant trading cycles in days (e.g., 23 day cycle) |
| Noise Filtering | Separates meaningful signal from random market noise |
| Trend Detection | Extracts clean trend lines from filtered signals |
| Market Insights | Automatic assessment of noise level, volatility, and trading conditions |

### Module 2: War Impact Analyzer

| Feature | Description |
|---------|-------------|
| Geopolitical Events | 4 real Israel Iran conflict dates (April October 2024) |
| Asset Classes | Oil ETF, Gold ETF, Defence stocks, Crude Oil, S&P 500, India NIFTY |
| 6 Panel Visualization | Price chart, returns chart, FFT before war, FFT after war, trend before, trend after |
| Red War Line | Vertical marker on price and return charts indicating exact event date |
| Metrics Comparison | Dominant cycle length, noise level, trend direction before vs after |
| Automatic Conclusion | Severity rating (SEVERE / MODERATE / STABLE) based on noise change |
| FFT Overlay | Direct comparison of frequency spectrums before and after event |

---

## 🔬 How FFT Works in SignalAlpha

### What is FFT?

Fast Fourier Transform converts a time domain signal (stock prices over time) into a frequency domain signal. This reveals repeating patterns that are invisible in the original price chart.

### In Simple Terms

| Concept | Meaning |
|---------|---------|
| Time Domain | Price on Day 1, Day 2, Day 3... |
| Frequency Domain | How often patterns repeat (every 10 days, every 23 days, etc.) |
| Magnitude | How strong that pattern is |
| Noise | Random daily fluctuations with no pattern |
| Signal | Meaningful repeating cycles |

### What the Frequency Cutoff Does

| Cutoff Value | What Gets Kept | Effect |
|--------------|----------------|--------|
| Lower (0.05) | Only long cycles (>20 days) | Smoother, misses short term moves |
| Optimal (0.1) | Cycles longer than 10 days | Balanced signal vs noise |
| Higher (0.3) | Short cycles (>3 days) | More detail but more noise |

SignalAlpha uses a fixed cutoff of 0.1 for consistent before vs after comparison.

---

## 📈 Sample Queries the App Answers

| Question | How SignalAlpha Answers |
|----------|------------------------|
| What is the dominant trading cycle of Reliance? | FFT spectrum shows peak magnitude at 23 days |
| Is the market driven by signal or noise? | Compare noise level vs signal level from FFT halves |
| Did the Iran drone attack disrupt oil markets? | Compare FFT spectrum before vs after April 13 2024 |
| Which asset is most sensitive to war? | Compare noise increase percentage across assets |
| Is the current trend reliable or just noise? | Filtered signal shows clean trend line |

---

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.12 or higher
pip package manager
