
using TorchSharp;
using static TorchSharp.torch;

namespace TSTemplate
{
    public class Program
    {
        static void Main(string[] args)
        {            
            new Program();
        }

        public Program()
        {
            var data = new Data(@"..\..\..\SIRDModels");
            Console.WriteLine($"Train: {data.TrainX.shape[0]} samples");
            Console.WriteLine($"Test: {data.TestX.shape[0]} samples");

            var nn1 = new NN1(4, 32, 4);
            var pred = nn1.forward(data.TrainX);
            Console.WriteLine(pred.shape);

        }
    }
}
