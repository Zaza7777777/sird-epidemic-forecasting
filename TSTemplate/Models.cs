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

  
}
