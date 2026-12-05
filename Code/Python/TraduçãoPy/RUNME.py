import warnings
from GenerateBasicResults import GenerateBasicResults
from generate_plots import generate_plots, print_table1
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "_func"))

# plotting / table scripts
# from Figures_1_5 import Figures_1_5
# from Figure_2 import Figure_2
# from Figures_3_4 import Figures_3_4
# from Figures_6_8 import Figures_6_8
# from Table_1 import Table_1
# from Figure_7 import Figure_7


warnings.filterwarnings("ignore")


print('****INPUT REQUIRED (1 of 2)****')
print('Enter 1 if you want to do structural identification i.e. Figures 6 and 8 and Table 1')
print('warning: takes a long time i.e. hours')

structural_decomposition = input('').strip()


print('****INPUT REQUIRED (2 of 2)****')
print('Enter 1 if you want to calculate the contribution of financial shocks to the output gap in the 2000s i.e. Figure 7')
print('warning: takes an extremely long time i.e. days')

financial_shocks_share = input('').strip()


results = GenerateBasicResults(
    structural_decomposition=structural_decomposition,
    financial_shocks_share=financial_shocks_share
)
generate_plots(results)

# Figures_1_5(results)
# Figure_2(results)
# Figures_3_4(results)

if structural_decomposition == '1':

    # generate_plots ja gera as Figuras 6/8 (contribuicao do choque
    # financeiro) quando 'shock_decom_sign' esta em results.
    print_table1(results)


if financial_shocks_share == '1':

    # Aviso: ~90 min nesta maquina para os 1000 sorteios posteriores do
    # artigo (ver run_figure7.py). Rode "python run_figure7.py <n> <n>" em
    # segundo plano se quiser uma escala reduzida so pra testar mecanica.
    from run_figure7 import run_figure7
    run_figure7(results['y'], 4, results['lambda'], results['dates'])