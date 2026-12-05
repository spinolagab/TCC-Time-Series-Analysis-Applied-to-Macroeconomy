"""
Teste do EMBI+ Risco-Brasil como ancora do choque financeiro no Brasil, lado a
lado com o Credito como ancora, nos MESMOS dados (painel dessazonalizado, 2003T1-2024T2):

  A) 11var_credito : 11 variaveis, ancora Credito (equivale ao estagio anterior, na amostra ate 2024T2)
  B) 12var_credito : 12 variaveis (EMBI entra no VAR como variavel comum), ancora Credito
  C) 12var_embi    : 12 variaveis, ancora EMBI  (B e C isolam o efeito da ancora: mesmo VAR, mesma RR)

LAMBDA FIXO (0,05), com sensibilidade em 0,02 e 0,1. Motivo: o criterio de escolha do artigo
(variancia do erro de previsao 1 passo a frente do PIB, treino nos 80 primeiros trimestres) nao
serve no Brasil: com 80 trimestres de treino sobram 6-12 de teste, e com uma janela de teste maior
a pandemia (erro enorme e imprevisivel) faz o criterio escolher sempre o menor lambda possivel
(VAR degenerado, ciclo ~0). O valor 0,05 e o otimo do estagio anterior (92 trimestres, teste de
2023T1 a 2025T4, todo pos-pandemia) e fica proximo do lambda dos EUA (0,064).

Saidas em Plots/EMBI/ (pasta nova); nenhum arquivo dos estagios anteriores e alterado.
Comparacao_evolucao_ancora.png reune os estagios: sem ajuste/Credito, com ajuste/Credito
(codigos antigos, amostra completa), e com ajuste nas configuracoes A e C (amostra ate 2024T2).

Uso:  python run_br_embi.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402

OUT = "Plots/EMBI"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAMS = [0.05, 0.02, 0.1]
LAM_PRINCIPAL = 0.05

RR11 = {"PIB": -1, "Consumo": -1, "IPCA": 0, "Producao_Industrial": -1, "Cap_Utilizacao": -1,
        "Selic": 0, "M1": 0, "M2": 0, "Credito": -1, "Ibovespa": -1, "Volatilidade_VIX": 1}
RR12 = dict(RR11, EMBI=1)
FIN12 = ["EMBI", "Credito", "Ibovespa", "Volatilidade_VIX"]

CONFIGS = {
    "11var_credito": dict(drop=["EMBI"], anchor="Credito", targets=["Ibovespa"], rr=RR11,
                          fin_vars=["Credito", "Ibovespa", "Volatilidade_VIX"],
                          rotulo="11 variáveis, âncora Crédito"),
    "12var_credito": dict(drop=[], anchor="Credito", targets=["Credito", "Ibovespa"], rr=RR12,
                          fin_vars=FIN12, rotulo="12 variáveis, âncora Crédito"),
    "12var_embi": dict(drop=[], anchor="EMBI", targets=["Credito", "Ibovespa"], rr=RR12,
                       fin_vars=FIN12, rotulo="12 variáveis, âncora EMBI"),
}


def pct_neg(s):
    n_t = s.shape[2]
    out = np.empty((n_t, n_t))
    for i in range(n_t):
        for k in range(n_t):
            out[k, i] = 100 * np.mean([np.corrcoef(s[4:, 0, i, j], s[:-4, 0, k, j])[0, 1] < 0 for j in range(s.shape[3])])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    res = {}
    for lam in LAMS:
        for conv in CONVERSOES:
            for nome, c in CONFIGS.items():
                r = ba.rodar(f"painel_core_12var_{conv}_sa.csv", c["anchor"], c["targets"], c["rr"],
                             c["fin_vars"], drop=c["drop"], lam_fixo=lam)
                res[(lam, nome, conv)] = r
                if lam == LAM_PRINCIPAL:
                    ba.figuras(r, OUT, f"BR_sa_{nome}_{conv}", f"{c['rotulo']}, {conv.replace('_', ' ')}, λ={lam}")

    dizer("=== TODAS as configuracoes e lambdas: narrativa, aceitacao, tamanho da contribuicao e concordancia entre metodos (PIB) ===")
    dizer(f"{'conversao':10s} {'lambda':>6s} {'config':14s} {'d.ancora':>8s} {'aceit.%':>8s} {'sd hiato':>8s} {'Chol':>5s} {'PF':>5s} {'Sinal':>5s}  {'c(C,PF)':>7s} {'c(C,S)':>7s} {'c(PF,S)':>7s}")
    for conv in CONVERSOES:
        for lam in LAMS:
            for nome in CONFIGS:
                m = ba.metricas(res[(lam, nome, conv)])
                dizer(f"{conv[:8]:10s} {lam:6.2f} {nome:14s} {m['delta']:+8.2f} {m['taxa']:>8s} {m['sd_hiato']:8.2f} "
                      f"{m['r_chol']:5.2f} {m['r_pf']:5.2f} {m['r_sign']:5.2f}  {m['c_chol_pf']:+7.2f} {m['c_chol_sign']:+7.2f} {m['c_pf_sign']:+7.2f}")
    dizer("  (referencia EUA: Chol 0,25 / PF 0,41 / corr(Chol,PF) 0,90; Brasil com ajuste, estagio anterior: Chol 0,20-0,21, PF 0,13-0,25, corr(Chol,PF) 0,46-0,69)")

    dizer(f"\n=== Hiato do PIB e contribuicao do choque (Cholesky | PF | Sinal) nas janelas de crise, lambda={LAM_PRINCIPAL} ===")
    for conv in CONVERSOES:
        for nome in CONFIGS:
            m = ba.metricas(res[(LAM_PRINCIPAL, nome, conv)])
            partes = "  ".join(f"{rot}: {m[rot][0]:+5.2f} ; {m[rot][1]:+5.2f} {m[rot][2]:+5.2f} {m[rot][3]:+5.2f}"
                               for rot in ["2008T4", "2009T1", "2020T1", "2020T2"])
            dizer(f"{conv[:6]:6s} {nome:14s} {partes}")

    dizer(f"\n=== Sensibilidade a conversao trimestral (media vs ultimo mes), lambda={LAM_PRINCIPAL}: diferenca maxima por bloco ===")
    dizer(f"{'config':14s} {'incond contemp':>15s} {'incond lag4':>12s} {'Chol cond':>10s} {'PF cond':>8s} {'Sign %':>7s}")
    for nome in CONFIGS:
        a_, b_ = res[(LAM_PRINCIPAL, nome, CONVERSOES[0])], res[(LAM_PRINCIPAL, nome, CONVERSOES[1])]

        def d(k, ka):
            return np.nanmax(np.abs(a_[k][ka] - b_[k][ka]))
        dizer(f"{nome:14s} {d('cc_chol','unconditional_contemporaneous'):15.3f} {d('cc_chol','lag_4_unconditional_Xcorrel'):12.3f} "
              f"{d('cc_chol','lag_4_conditional_Xcorrel'):10.3f} {d('cc_pf','lag_4_conditional_Xcorrel'):8.3f} "
              f"{np.abs(pct_neg(a_['sign_all']['cycle']) - pct_neg(b_['sign_all']['cycle'])).max():7.1f}")
    dizer("  (referencia EUA, ultimo mes vs oficial: incond <= 0,07 ; Cholesky cond <= 0,14 ; PF cond <= 0,09 ; Sign % <= 5,9)")

    # ---- figura de evolucao (conversao por media) ----
    from GenerateBasicResults_BR import GenerateBasicResults_BR
    estagios = []
    for sa_flag, rot in [(False, "1) sem ajuste sazonal\nâncora Crédito\n2003T1-2025T4"),
                         (True, "2) com ajuste sazonal\nâncora Crédito\n2003T1-2025T4")]:
        with contextlib.redirect_stdout(io.StringIO()):
            r = GenerateBasicResults_BR("medias_trimestrais", True, 1000, 0, seasonal_adjusted=sa_flag)
        estagios.append((rot, r["dates"], r["BN_cycle"][:, 0], r["shock_decom_cholesky"]["cycle"][:, 8, 0],
                         r["shock_decom_PF"]["cycle"][:, 0, 0], r["shock_decom_sign"]["cycle"][:, 0, 0]))
    for nome, rot in [("11var_credito", "3) com ajuste, âncora Crédito\n(11 var., λ=0,05)\n2003T1-2024T2"),
                      ("12var_embi", "4) com ajuste, âncora EMBI\n(12 var., λ=0,05)\n2003T1-2024T2")]:
        r = res[(LAM_PRINCIPAL, nome, "medias_trimestrais")]
        ch, pf, sg = ba.contribuicoes(r, 0)
        estagios.append((rot, r["dates"], r["BN"][:, 0], ch, pf, sg))

    fig, axes = plt.subplots(len(estagios), 3, figsize=(16, 3.2 * len(estagios)), sharex=True)
    for i, (rot, d, cyc, c1, c2, c3) in enumerate(estagios):
        for j, (nome, s) in enumerate([("Cholesky", c1), ("Penalty Function", c2), ("Sign Restrictions", c3)]):
            ax = axes[i, j]
            ax.bar(d, s, color="r", edgecolor="r", width=0.18)
            ax.plot(d, cyc, "-k", linewidth=1.8)
            ax.axhline(0, color="k", lw=1)
            if i == 0:
                ax.set_title(nome)
            if j == 0:
                ax.set_ylabel(rot, fontsize=8)
    fig.suptitle("Evolução da análise (conversão por média): contribuição do choque financeiro (vermelho) ao hiato do PIB (preto)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/Comparacao_evolucao_ancora.png")
    plt.close(fig)

    with open(f"{OUT}/resumo_embi.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


if __name__ == "__main__":
    main()
