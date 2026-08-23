using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using static TorchSharp.torch;
using TorchSharp;


namespace TSTemplate
{

    //what type of input does forward take
    //what type of output does forward return
    public class NN1 : nn.Module<Tensor, Tensor>
    {
        private nn.Module<Tensor, Tensor> lin1;
        private nn.Module<Tensor, Tensor> lin2;

        public NN1(int NrInputs, int NrHidden, int NrOutputs) : base(nameof(NN1))
        {
            lin1 = nn.Linear(NrInputs, NrHidden);
            lin2 = nn.Linear(NrHidden, NrOutputs);
            RegisterComponents();
        }

        public override Tensor forward(Tensor input)
        {
            //functional has all the activation functions in them
            var y = nn.functional.tanh(lin1.forward(input));
            var o = lin2.forward(y);
            return o;
        }
    }

    public class NN2 : nn.Module<Tensor, Tensor>
    {
        private nn.Module<Tensor, Tensor?, (Tensor, Tensor)> rnn1;
        private nn.Module<Tensor, Tensor> lin2;

        public NN2(int NrInputs, int NrHidden, int NrOutputs) : base(nameof(NN2))
        {
            rnn1 = nn.RNN(NrInputs, NrHidden, batchFirst: true);
            lin2 = nn.Linear(NrHidden, NrOutputs);
            RegisterComponents();
        }

        public override Tensor forward(Tensor input)
        {
            var (y, h) = rnn1.forward(input, null);
            var o = lin2.forward(y);   // no extra activation - RNN already applies tanh internally
            return o;
        }
    }



    public class NN3 : nn.Module<Tensor, Tensor>
    {
        private nn.Module<Tensor, (Tensor, Tensor)?, (Tensor, Tensor, Tensor)> lstm1;
        private nn.Module<Tensor, Tensor> lin2;

        public NN3(int NrInputs, int NrHidden, int NrOutputs) : base(nameof(NN3))
        {
            lstm1 = nn.LSTM(NrInputs, NrHidden, batchFirst: true);
            lin2 = nn.Linear(NrHidden, NrOutputs);
            RegisterComponents();
        }

        public override Tensor forward(Tensor input)
        {
            var (y, _, _) = lstm1.forward(input, null);
            var o = lin2.forward(y);   // no extra activation - LSTM already applies tanh internally
            return o;
        }
    }


    public class NN4 : nn.Module<Tensor, Tensor>
    {
        private nn.Module<Tensor, Tensor?, (Tensor, Tensor)> gru1;
        private nn.Module<Tensor, Tensor> lin2;

        public NN4(int NrInputs, int NrHidden, int NrOutputs) : base(nameof(NN4))
        {
            gru1 = nn.GRU(NrInputs, NrHidden, batchFirst: true);
            lin2 = nn.Linear(NrHidden, NrOutputs);
            RegisterComponents();
        }

        public override Tensor forward(Tensor input)
        {
            var (y, h) = gru1.forward(input, null);
            var o = lin2.forward(y);   // no extra activation - GRU already applies tanh internally
            return o;
        }
    }




    public class NN5 : nn.Module<Tensor, Tensor>
    {
        private nn.Module<Tensor, Tensor?, (Tensor, Tensor)> rnn1;
        private nn.Module<Tensor, (Tensor, Tensor)?, (Tensor, Tensor, Tensor)> lstm1;
        private nn.Module<Tensor, Tensor?, (Tensor, Tensor)> gru1;
        private nn.Module<Tensor, Tensor> lin2;

        public NN5(int NrInputs, int NrHidden, int NrOutputs) : base(nameof(NN5))
        {
            rnn1 = nn.RNN(NrInputs, NrHidden, batchFirst: true);
            lstm1 = nn.LSTM(NrInputs, NrHidden, batchFirst: true);
            gru1 = nn.GRU(NrInputs, NrHidden, batchFirst: true);
            lin2 = nn.Linear(NrHidden, NrOutputs);
            RegisterComponents();
        }

        public override Tensor forward(Tensor input)
        {
            var (y1, _) = rnn1.forward(input, null);
            var (y2, _, _) = lstm1.forward(input, null);
            var (y3, _) = gru1.forward(input, null);
            var sum = y1 + y2 + y3;   // combine the three layers' outputs
            var o = lin2.forward(sum);
            return o;
        }
    }

}
