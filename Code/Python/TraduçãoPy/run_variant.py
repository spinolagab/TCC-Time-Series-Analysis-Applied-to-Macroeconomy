"""
Roda o pipeline completo (Table 1, Figuras 6/8, Figura 7 com posterior
completa) para uma variante de conversao mensal->trimestral dos dados
americanos, e copia as saidas para Plots/ com o prefixo EUA_<tag>_.

Nao reescreve generate_plots.py / run_figure7.py (ja validados) -- so
orquestra em cima deles, gerando primeiro numa pasta temporaria e depois
copiando com o prefixo certo.

Uso:
    python run_variant.py <variant> <tag> [n_workers]

    variant: baseline | medias_trimestrais | ultimo_mes_trimestre
    tag:     prefixo usado nos arquivos finais, ex. EUA_medias_trimestrais
"""
import os
import shutil
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from generate_plots import generate_plots, print_table1  # noqa: E402
from run_figure7 import run_figure7  # noqa: E402


def run_variant(variant, tag, n_workers=1, final_dir="Plots"):
    tmp_dir = os.path.join(final_dir, f"_tmp_{variant}")
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)

    t0 = time.time()
    print(f"[{tag}] GenerateBasicResults (Choleski + Penalty Function + FRS_Sign_Narrative na moda)...")
    results = GenerateBasicResults('1', '1', variant=variant)
    print(f"[{tag}] GenerateBasicResults pronto em {time.time()-t0:.1f}s")

    generate_plots(results, output_dir=tmp_dir)
    print_table1(results, output_dir=tmp_dir)

    if os.path.exists('sign_results.npz'):
        shutil.move('sign_results.npz', os.path.join(tmp_dir, 'sign_results.npz'))

    t1 = time.time()
    print(f"[{tag}] Figura 7 (posterior completa, {n_workers} workers)...")
    run_figure7(results['y'], 4, results['lambda'], results['dates'],
                output_dir=tmp_dir, n_workers=n_workers)
    print(f"[{tag}] Figura 7 pronta em {(time.time()-t1)/60:.1f} min")

    for fname in os.listdir(tmp_dir):
        shutil.copy(os.path.join(tmp_dir, fname), os.path.join(final_dir, f"{tag}_{fname}"))

    print(f"[{tag}] Concluido em {(time.time()-t0)/60:.1f} min. Saidas em {final_dir}/{tag}_*")


if __name__ == '__main__':
    variant = sys.argv[1]
    tag = sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    run_variant(variant, tag, n_workers=n_workers)
