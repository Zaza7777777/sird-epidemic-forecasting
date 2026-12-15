using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;

namespace SirdForecast
{
    internal class Data
    {
        public Tensor TrainX, TrainY, TestX, TestY;

        //mem part:
        public Tensor TrainXSeq, TrainYSeq, TestXSeq, TestYSeq;

        public Data(string folder)
        {
            var xs = new List<double[]>();
            var ys = new List<double[]>();

            //for mem part:
            var allSeries = new List<double[][]>();

            for (int i = 1; i <= 1000; i++)
            {
                var lines = File.ReadAllLines($"{folder}\\SIRD{i}.csv").Skip(1).ToArray();
                var weeks = lines.Select(l => l.Split(',').Select(double.Parse).ToArray()).ToArray();
                //mem part:
                allSeries.Add(weeks);

                for (int t = 0; t < weeks.Length - 1; t++)
                {
                    xs.Add(weeks[t]);
                    ys.Add(weeks[t + 1]);
                }
            }

            int nTrain = (int)(xs.Count * 0.8);

            //splitting the stuff over here.
            TrainX = ToTensor(xs.Take(nTrain).ToList());
            TrainY = ToTensor(ys.Take(nTrain).ToList());
            TestX = ToTensor(xs.Skip(nTrain).ToList());
            TestY = ToTensor(ys.Skip(nTrain).ToList());

            //if has memory

            int nTrainFiles = 800;
            var trainSeries = allSeries.Take(nTrainFiles).ToList();
            var testSeries = allSeries.Skip(nTrainFiles).ToList();

            (TrainXSeq, TrainYSeq) = BuildSeq(trainSeries);
            (TestXSeq, TestYSeq) = BuildSeq(testSeries);

        }

        private Tensor ToTensor(List<double[]> rows)
        {
            var flat = rows.SelectMany(r => r.Select(v => (float)(v / 1000.0))).ToArray();
            return tensor(flat).reshape(rows.Count, 4);
        }

        //mem part:
        private (Tensor, Tensor) BuildSeq(List<double[][]> series)
        {
            int P = series[0].Length - 1; 
            var xs = new List<double[]>();
            var ys = new List<double[]>();
            foreach (var s in series)
                for (int t = 0; t < P; t++)
                {
                    xs.Add(s[t]);
                    ys.Add(s[t + 1]);
                }
            return (ToTensorSeq(xs, series.Count, P), ToTensorSeq(ys, series.Count, P));
        }

        private Tensor ToTensorSeq(List<double[]> rows, int batch, int steps)
        {
            var flat = rows.SelectMany(r => r.Select(v => (float)(v / 1000.0))).ToArray();
            return tensor(flat).reshape(batch, steps, 4);
        }


    }
}

