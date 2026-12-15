<div align="center">

# SIRD Epidemic Forecasting with TorchSharp

**Five neural networks, from a plain MLP to a combined RNN, LSTM and GRU model, competing to forecast how an epidemic spreads week by week. Built in C# with TorchSharp.**

![C#](https://img.shields.io/badge/C%23-512BD4?logo=dotnet&logoColor=white)
![.NET](https://img.shields.io/badge/.NET-8.0-512BD4?logo=dotnet&logoColor=white)
![TorchSharp](https://img.shields.io/badge/TorchSharp-0.105-EE4C2C?logo=pytorch&logoColor=white)
![Models](https://img.shields.io/badge/models-MLP%20·%20RNN%20·%20LSTM%20·%20GRU-0A66C2)

</div>

---

## About

The SIRD model splits a population into four groups: **S**usceptible, **I**nfected, **R**ecovered and **D**ead. Given this week's numbers, can a neural network predict next week's?

This project trains and compares five architectures on 1,000 simulated outbreaks, to see whether models with memory (recurrent networks) beat a model that only sees the current week.

Built as an assignment during my BSc Honours at Nelson Mandela University.

## The data

`SirdForecast/SIRDModels/` holds 1,000 simulated outbreaks (`SIRD1.csv` to `SIRD1000.csv`). Each one is 51 weeks of S, I, R and D counts for a population of 1,000.

| Step | What happens |
|---|---|
| Scale | Every count is divided by 1,000, so values sit between 0 and 1 |
| Pairs | Each week becomes an input and the following week becomes the target |
| Split | The MLP uses an 80/20 split of all week pairs. The recurrent models use the first 800 outbreaks as whole sequences for training and the last 200 for testing |

## The models

| Model | Architecture | Sees history? |
|---|---|---|
| **NN1** | Linear (4 → 32), tanh, Linear (32 → 4) | No, one week at a time |
| **NN2** | RNN (32 hidden), Linear output | Yes |
| **NN3** | LSTM (32 hidden), Linear output | Yes |
| **NN4** | GRU (32 hidden), Linear output | Yes |
| **NN5** | RNN, LSTM and GRU side by side, outputs summed, Linear output | Yes |

All five are trained the same way: mean squared error loss, the Adam optimiser at a learning rate of 0.001, and 500 epochs. Each reports its training loss every 50 epochs and a final test loss, so they can be compared directly.

The combined model (NN5) also writes `NN5_predictions.csv`, with true against predicted S, I, R and D for 4 test outbreaks, ready for plotting.

## Run it

1. Open `SirdForecast.sln` in Visual Studio 2022 (Windows, .NET 8).
2. Restore NuGet packages. TorchSharp and the CPU build of libtorch are pulled in automatically.
3. Press **F5**. The console shows training progress and the final test loss for each model.

> libtorch is a large download (about 200 MB) the first time you restore packages.

## Project structure

```
SirdForecast/
├── Program.cs          # Trains and evaluates the five models
├── Models.cs           # NN1 to NN5
├── Data.cs             # Loads the CSVs, scales them, builds train and test tensors
├── SirdForecast.csproj
└── SIRDModels/         # 1,000 simulated outbreaks
SirdForecast.sln
```

## Author

**Zahid Uddin**, BSc Honours in Computer Science and Information Systems, Nelson Mandela University

[Portfolio](https://zahiduddin.netlify.app) · [LinkedIn](https://www.linkedin.com/in/zahid-uddin-8b0796264)
