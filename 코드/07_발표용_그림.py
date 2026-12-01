# 07. 발표용 그림 (글씨를 키운 산점도·변수 중요도) - 02, 03번 실행 후 사용
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, koreanize_matplotlib
from adjustText import adjust_text
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import os
D = '../데이터/' if os.path.isdir('../데이터') else ''
OUT = '../그림/' if os.path.isdir('../그림') else ''
plt.rcParams['axes.unicode_minus']=False
# fig2 발표용
s=pd.read_csv(D+'dessert_summary.csv').set_index('dessert')
fig, ax = plt.subplots(figsize=(9.6, 6.65))
pal = {'유행디저트': '#2a6fdb', '스테디': '#888888', '현재유행': '#e0662b'}
lab = {'유행디저트': '유행 디저트', '스테디': '스테디셀러', '현재유행': '현재 유행 중'}
rng = np.random.default_rng(0)
jx = s['상승기간(주)'].astype(float) * np.exp(rng.uniform(-0.08, 0.08, len(s)))
jy = s['인기유지(주)'].astype(float) * np.exp(rng.uniform(-0.08, 0.08, len(s)))
for t in pal:
    m = s['유형'] == t
    ax.scatter(jx[m], jy[m], s=110, color=pal[t], label=lab[t], alpha=.9, edgecolor='white', zorder=3)
texts = [ax.text(x, y, n.replace('고디바모찌','고디바 모찌'), fontsize=12.5) for n, x, y in zip(s.index, jx, jy)]
ax.set_xscale('log'); ax.set_yscale('log')
for axis, ticks in [(ax.xaxis, [2, 4, 8, 16, 32, 64, 128, 256, 512]), (ax.yaxis, [4, 8, 16, 32, 64, 128, 256])]:
    axis.set_major_locator(FixedLocator(ticks)); axis.set_major_formatter(FixedFormatter([str(t) for t in ticks])); axis.set_minor_locator(NullLocator())
ax.tick_params(labelsize=13)
ax.set_xlabel('상승기간 (최고점까지 오른 주 수)', fontsize=15)
ax.set_ylabel('인기유지 (최고점의 절반 이상인 주 수)', fontsize=15)
ax.legend(fontsize=13, loc='upper left'); ax.grid(alpha=.3)
adjust_text(texts, x=list(jx), y=list(jy), ax=ax, expand=(1.3, 1.6), arrowprops=dict(arrowstyle='-', color='#999', lw=0.7))
plt.tight_layout(); plt.savefig(OUT+'fig2_상승속도_vs_인기유지_발표용.png', dpi=150)
# fig8 발표용
imp=pd.read_csv(D+'feature_importance.csv',index_col=0).iloc[:,0].sort_values()
NICE = {'뾰족함': '뾰족함', '변화율_4주': '최근 4주 변화율', '변화율_1주': '최근 1주 변화율',
        '변동성_8주': '변동성 (최근 8주)', '최고점후_경과주': '최고점 이후 지난 주', '현재_최고점비율': '지금 ÷ 최고점',
        '상승기간': '최고점까지 오른 기간', '유행시작후_경과주': '유행 시작 후 지난 주', '월': '월 (계절)'}
fig, ax = plt.subplots(figsize=(8.9, 6.0))
colors = ['#e0662b' if v >= imp.nlargest(2).min() else '#7aa6e8' for v in imp]
ax.barh([NICE[i] for i in imp.index], imp.values, color=colors, height=.65)
for i, v in enumerate(imp.values):
    ax.text(v, i, f' {v:.3f}', va='center', ha='left', fontsize=14)
ax.set_xlim(0, imp.max() * 1.15)
ax.tick_params(axis='y', labelsize=15); ax.tick_params(axis='x', labelsize=12)
ax.set_xlabel('랜덤포레스트 기본 중요도 (9개 합 = 1, 클수록 중요)', fontsize=13)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.grid(axis='x', alpha=.3)
plt.tight_layout(); plt.savefig(OUT+'fig8_변수중요도_발표용.png', dpi=150)
