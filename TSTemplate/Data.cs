using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;

namespace TSTemplate
{
    internal class Data
    {
        public Tensor TrainX, TrainY, TestX, TestY;

        public Data(string folder)
        {
            var xs = new List<double[]>();
            var ys = new List<double[]>();

            for (int i = 1; i <= 1000; i++)
            {
                var lines = File.ReadAllLines($"{folder}\\SIRD{i}.csv").Skip(1).ToArray();
                var weeks = lines.Select(l => l.Split(',').Select(double.Parse).ToArray()).ToArray();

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
        }

        private Tensor ToTensor(List<double[]> rows)
        {
            var flat = rows.SelectMany(r => r.Select(v => (float)(v / 1000.0))).ToArray();
            return tensor(flat).reshape(rows.Count, 4);
        }




    }
}

