
using TorchSharp;
using TorchSharp.Modules;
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
            //Load data
            var data = new Data(@"..\..\..\SIRDModels");
            //var data = new Data(@"C:\Users\s225276224\Documents\GitHub\EVOS-ASS2-REAL\TSTemplate\SIRDModels");

            Console.WriteLine($"Train: {data.TrainX.shape[0]} samples");
            Console.WriteLine($"Test: {data.TestX.shape[0]} samples");

            Console.WriteLine();
            Console.WriteLine();

            // ---------------------------------- NN1 --------------------------------------------------------------
            var nn1 = new NN1(4, 32, 4); //NN1(int NrInputs, int NrHidden, int NrOutputs)



            var loss = nn.MSELoss();//measuring -> mean squared error
            var optimizer = torch.optim.Adam(nn1.parameters(), lr: 0.001); //updating with learning rate of 0.001
            //(what to update, the learning rate)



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
                    Console.WriteLine($"NN1 Epoch {epoch}: train loss = {error.item<float>():F6}");
            }


            nn1.eval(); // switching the mode here
            using (torch.no_grad()) //because gradient tracking is on by default
            {
                var testPred = nn1.forward(data.TestX); // predictions
                var testLoss = loss.forward(testPred, data.TestY); // measure the error
                Console.WriteLine($"Final test loss = {testLoss.item<float>():F6}");
            }

            Console.WriteLine();
            Console.WriteLine();

            // ---------------------------------- NN2 --------------------------------------------------------------


            var nn2 = new NN2(4, 32, 4);
            var loss2 = nn.MSELoss();
            var optimizer2 = torch.optim.Adam(nn2.parameters(), lr: 0.001);

            for (int epoch = 0; epoch <= epochs; epoch++)
            {
                nn2.train();
                var pred = nn2.forward(data.TrainXSeq);         
                var error = loss2.forward(pred, data.TrainYSeq); 
                nn2.zero_grad();
                error.backward();
                optimizer2.step();

                if (epoch % 50 == 0)
                    Console.WriteLine($"NN2 Epoch {epoch}: train loss = {error.item<float>():F6}");
            }

            nn2.eval();
            using (torch.no_grad())
            {
                var testPred = nn2.forward(data.TestXSeq);
                var testLoss = loss2.forward(testPred, data.TestYSeq);
                Console.WriteLine($"NN2 Final test loss = {testLoss.item<float>():F6}");
            }


            Console.WriteLine();
            Console.WriteLine();

            // ---------------------------------- NN3 --------------------------------------------------------------

            var nn3 = new NN3(4, 32, 4);
            var loss3 = nn.MSELoss();
            var optimizer3 = torch.optim.Adam(nn3.parameters(), lr: 0.001);

            for(int epoch = 0; epoch <= epochs; epoch++)
            {
                nn3.train();
                var pred = nn3.forward(data.TrainXSeq);
                var error = loss3.forward(pred, data.TrainYSeq);
                nn3.zero_grad();
                error.backward();
                optimizer3.step();

                if (epoch % 50 == 0)
                    Console.WriteLine($"NN3 Epoch {epoch}: train loss = {error.item<float>():F6}");
            }

            nn3.eval();
            using (torch.no_grad())
            {
                var testPred = nn3.forward(data.TestXSeq);
                var testLoss = loss3.forward(testPred, data.TestYSeq);
                Console.WriteLine($"NN3 Final test loss = {testLoss.item<float>():F6}");
            }

            Console.WriteLine();
            Console.WriteLine();

            // ---------------------------------- NN4 --------------------------------------------------------------

            var nn4 = new NN4(4, 32, 4);
            var loss4 = nn.MSELoss();
            var optimizer4 = torch.optim.Adam(nn4.parameters(), lr: 0.001);

            for (int epoch = 0; epoch <= epochs; epoch++)
            {
                nn4.train();
                var pred = nn4.forward(data.TrainXSeq);
                var error = loss4.forward(pred, data.TrainYSeq);
                nn4.zero_grad();
                error.backward();
                optimizer4.step();

                if (epoch % 50 == 0)
                    Console.WriteLine($"NN4 Epoch {epoch}: train loss = {error.item<float>():F6}");
            }

            nn4.eval();
            using (torch.no_grad())
            {
                var testPred = nn4.forward(data.TestXSeq);
                var testLoss = loss4.forward(testPred, data.TestYSeq);
                Console.WriteLine($"NN4 Final test loss = {testLoss.item<float>():F6}");
            }

            Console.WriteLine();
            Console.WriteLine();

            // ---------------------------------- NN5 --------------------------------------------------------------


            var nn5 = new NN5(4, 32, 4);
            var loss5 = nn.MSELoss();
            var optimizer5 = torch.optim.Adam(nn5.parameters(), lr: 0.001);

            for (int epoch = 0; epoch <= epochs; epoch++)
            {
                nn5.train();
                var pred = nn5.forward(data.TrainXSeq);
                var error = loss5.forward(pred, data.TrainYSeq);
                nn5.zero_grad();
                error.backward();
                optimizer5.step();

                if (epoch % 50 == 0)
                    Console.WriteLine($"NN5 Epoch {epoch}: train loss = {error.item<float>():F6}");
            }

            //graph part inlcuded here too


            nn5.eval();
            using (torch.no_grad())
            {
                var testPred = nn5.forward(data.TestXSeq);
                var testLoss = loss5.forward(testPred, data.TestYSeq);
                Console.WriteLine($"NN5 Final test loss = {testLoss.item<float>():F6}");

               
                using (var sw = new StreamWriter("NN5_predictions.csv"))
                {
                    sw.WriteLine("Sequence,Week,S_true,I_true,R_true,D_true,S_pred,I_pred,R_pred,D_pred");
                    int nSeq = 4;
                    int nWeeks = (int)data.TestYSeq.shape[1]; 
                    for (int seq = 0; seq < nSeq; seq++)
                    {
                        for (int t = 0; t < nWeeks; t++)
                        {
                            var yt = data.TestYSeq[seq, t] * 1000;
                            var pt = testPred[seq, t] * 1000;
                            sw.WriteLine($"{seq},{t}," +
                                $"{yt[0].item<float>()},{yt[1].item<float>()},{yt[2].item<float>()},{yt[3].item<float>()}," +
                                $"{pt[0].item<float>()},{pt[1].item<float>()},{pt[2].item<float>()},{pt[3].item<float>()}");
                        }
                    }
                }
                Console.WriteLine("NN5_predictions.csv");
            }

            Console.WriteLine();
            Console.WriteLine();

        }
    }
}
