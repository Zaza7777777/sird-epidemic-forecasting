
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
            // 1. Load data
            //var data = new Data(@"..\..\..\SIRDModels");
            var data = new Data(@"C:\Users\s225276224\Documents\GitHub\EVOS-ASS2-REAL\TSTemplate\SIRDModels");

            Console.WriteLine($"Train: {data.TrainX.shape[0]} samples");
            Console.WriteLine($"Test: {data.TestX.shape[0]} samples");

            // 2. Build the network
            var nn1 = new NN1(4, 32, 4); //NN1(int NrInputs, int NrHidden, int NrOutputs)


            // 3. Set up loss function and optimizer
            var loss = nn.MSELoss();//measuring -> mean squared error
            var optimizer = torch.optim.Adam(nn1.parameters(), lr: 0.001); //updating with learning rate of 0.001
            //(what to update, the learning rate)


            // 4. Training loop
            int epochs = 500;
            for (int epoch = 0; epoch <= epochs; epoch++)
            {
                nn1.train(); //mode change to training

                var pred = nn1.forward(data.TrainX); //predicts
                var error = loss.forward(pred, data.TrainY); //measure error

                nn1.zero_grad(); //reseting things to original
                error.backward(); // diagnoses like a doctor
                optimizer.step(); // acts on the gradients (diagnoses)

                if (epoch % 50 == 0)
                    Console.WriteLine($"Epoch {epoch}: train loss = {error.item<float>():F6}");
            }

            // 5. Evaluate on test set
            nn1.eval(); // switching the mode here
            using (torch.no_grad()) //because gradient tracking is on by default
            {
                var testPred = nn1.forward(data.TestX); // predictions
                var testLoss = loss.forward(testPred, data.TestY); // measure the error
                Console.WriteLine($"Final test loss = {testLoss.item<float>():F6}");
            }
        }
    }
}
