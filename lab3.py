from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.datasets import load_iris


folder = Path(__file__).parent / "results"
folder.mkdir(exist_ok=True)


def save_table(table, name):
    table.to_csv(folder / name, index=False, encoding="utf-8-sig")


def save_plot(name):
    plt.savefig(folder / name, dpi=200, bbox_inches="tight")
    plt.close()


def save_html(plot, name):
    plot.update_layout(template="plotly_white", font_size=15)
    plot.write_html(folder / name, include_plotlyjs=True)


rng = np.random.default_rng(67)
a = rng.normal(0, 1, 1000)
b = rng.uniform(-3, 3, 1000)
c1 = rng.normal(-2, 0.5, 500)
c2 = rng.normal(2, 0.5, 500)
c = np.concatenate([c1, c2])
rng.shuffle(c)

letters = ["A", "B", "C"]
samples = pd.DataFrame({"A": a, "B": b, "C": c})
save_table(samples, "samples.csv")

data = load_iris(as_frame=True)
iris = data.data.copy()
cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris.columns = cols
names = data.target_names
species = []
for number in data.target:
    species.append(names[number])
iris["species"] = species
save_table(iris, "iris.csv")

out = open(folder / "output.txt", "w", encoding="utf-8")
out.write("1. Первые пять строк Iris\n")
out.write(iris.head().to_string(index=False) + "\n")
out.write("Размер таблицы " + str(iris.shape) + "\n")
out.write("\nТипы столбцов\n" + iris.dtypes.to_string() + "\n")
out.write("\nПропуски\n" + iris.isna().sum().to_string() + "\n")
out.write("\nЧисло растений каждого вида\n")
groups = {}
widths = {}
counts = []
for name in names:
    rows = iris[iris["species"] == name]
    groups[name] = rows["petal_length"].to_numpy()
    widths[name] = rows["petal_width"].to_numpy()
    counts.append(len(rows))
    out.write(f"{name} {len(rows)}\n")


def stats(name, x):
    low = min(x)
    high = max(x)
    mean = np.mean(x)
    median = np.median(x)
    std = np.std(x, ddof=1)
    q1 = np.quantile(x, 0.25)
    q3 = np.quantile(x, 0.75)
    return [name, len(x), low, high, mean, median, std, q1, q3, high - low, q3 - q1]


header = ["name", "n", "min", "max", "mean", "median", "std", "Q1", "Q3", "R", "IQR"]
rows = []
for name in letters:
    rows.append(stats(name, samples[name]))
for name in cols:
    rows.append(stats(name, iris[name]))

summary = pd.DataFrame(rows, columns=header)
out.write("\n2. Сводные характеристики\n")
out.write(summary.round(4).to_string(index=False) + "\n")
save_table(summary, "summary.csv")

rows = []
for name in names:
    rows.append(stats(name, groups[name]))

petals = pd.DataFrame(rows, columns=header)
out.write("\nДлина лепестка по видам, см\n")
out.write(petals.round(4).to_string(index=False) + "\n")
save_table(petals, "petal_length.csv")

best = 0
for i in range(3):
    if summary["std"][i] > summary["std"][best]:
        best = i
out.write("Наибольшее стандартное отклонение у " + summary["name"][best] + "\n")

best = 3
for i in range(3, len(summary)):
    if summary["IQR"][i] > summary["IQR"][best]:
        best = i
out.write("Наибольший IQR у " + summary["name"][best] + "\n")

sorted_a = np.sort(a)
out.write("\nВыборка A по возрастанию\n")
out.write("Первые пять " + str(sorted_a[:5]) + "\n")
out.write("Последние пять " + str(sorted_a[-5:]) + "\n")
save_table(pd.DataFrame({"A": sorted_a}), "sorted_a.csv")
out.write("\n3. Распределение значений A, B и C\n")
for name in letters:
    count = 0
    for value in samples[name]:
        if -0.5 < value < 0.5:
            count += 1
    out.write(f"{name} между -0,5 и 0,5 {count}\n")
out.write("Два центральных элемента C " + str(np.sort(c)[499:501]) + "\n")


colors = ["#146998", "#BD501E", "#16826B"]
plt.rcParams["font.size"] = 12
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
left = min(min(a), min(b), min(c))
right = max(max(a), max(b), max(c))
edges = np.linspace(left, right, 21)

fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
for i in range(3):
    name = letters[i]
    ax = axes[i]
    x = samples[name]
    ax.hist(x, bins=edges, color=colors[i], edgecolor="white")
    ax.axvline(x.mean(), color="#242431", lw=3, label="Среднее")
    ax.axvline(x.median(), color="#F6AC25", lw=2, ls="--", label="Медиана")
    ax.set(title=name, xlabel="Значение", xticks=[-3, 0, 3])
axes[0].set_ylabel("Число наблюдений")
axes[1].legend(fontsize=10, loc="upper left")
fig.suptitle("Распределение значений в выборках A, B и C")
fig.tight_layout()
save_plot("01_samples.png")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
sizes = [5, 15, 40]
for i in range(3):
    bins = sizes[i]
    ax = axes[i]
    hist = ax.hist(c, bins=bins, range=(left, right), color=colors[2], edgecolor="white")
    out.write(f"\nЧисло интервалов для C {bins}\n")
    out.write(str(hist[0].astype(int)) + "\n")
    ax.set(title=str(bins) + " интервалов", xlabel="Значение", xticks=[-3, 0, 3])
axes[0].set_ylabel("Число наблюдений")
fig.suptitle("Как число интервалов влияет на вид гистограммы C")
fig.tight_layout()
save_plot("02_bins.png")

fig, ax = plt.subplots(figsize=(7, 3.3))
bars = ax.bar(names, counts, width=0.56, color=colors)
labels = []
for n in counts:
    share = 100 * n / len(iris)
    labels.append(f"{n} ({share:.1f} %)".replace(".", ","))
ax.bar_label(bars, labels=labels, padding=4)
ax.set(ylim=(0, 62), xlabel="Вид", ylabel="Число растений", title="Состав выборки Iris")
save_plot("03_species.png")

fig, ax = plt.subplots(figsize=(7, 4))
lengths = []
for name in names:
    lengths.append(groups[name])
boxes = ax.boxplot(lengths, whis=1.5, patch_artist=True,
                   medianprops={"color": "black", "linewidth": 2})
for i in range(3):
    boxes["boxes"][i].set(facecolor=colors[i], alpha=0.55)
ax.set_xticks([1, 2, 3], names)
ax.set(xlabel="Вид", ylabel="Длина лепестка, см", title="Длина лепестка у трёх видов ирисов")
save_plot("04_box.png")

title = "Связь длины и ширины лепестка"
length = "Длина лепестка, см"
width = "Ширина лепестка, см"
fig, ax = plt.subplots(figsize=(8, 4.2))
plot = go.Figure()
for i in range(3):
    name = names[i]
    x = groups[name]
    y = widths[name]
    ax.scatter(x, y, color=colors[i], label=name, s=48, alpha=0.75, edgecolor="white", lw=0.5)
    plot.add_scatter(x=x, y=y, mode="markers", name=name,
                     marker=dict(color=colors[i], size=10, opacity=0.75),
                     hovertemplate="Длина %{x:.1f} см<br>Ширина %{y:.1f} см")
ax.set(title=title, xlabel=length, ylabel=width)
ax.legend(loc="upper left")
save_plot("05_scatter.png")
plot.update_layout(title=title, xaxis_title=length, yaxis_title=width, legend_title="Вид")
save_html(plot, "05_scatter.html")

corr = iris[cols].corr()
out.write("\nКорреляции Пирсона\n")
out.write(corr.round(4).to_string() + "\n")
save_table(corr.reset_index(), "correlation.csv")
title = "Корреляции Пирсона в выборке Iris"
labels = ["Длина\nчашелистика", "Ширина\nчашелистика", "Длина\nлепестка", "Ширина\nлепестка"]
fig, ax = plt.subplots(figsize=(8, 4.7))
mat = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
ax.set_xticks(range(4), labels, fontsize=11)
ax.set_yticks(range(4), labels, fontsize=11)
ax.set_title(title, pad=12)

values = corr.to_numpy()
best = 0
for i in range(4):
    for j in range(4):
        r = values[i][j]
        color = "black"
        if abs(r) > 0.6:
            color = "white"
        ax.text(j, i, f"{r:.2f}", ha="center", va="center", color=color, fontsize=14)
        if i < j and abs(r) > abs(best):
            best = r
            pair = [cols[i], cols[j]]
out.write(f"Самая сильная связь {pair} {best}\n")
fig.colorbar(mat, ax=ax, label="Коэффициент r")
save_plot("06_corr.png")

labels = ["Длина чашелистика", "Ширина чашелистика", "Длина лепестка", "Ширина лепестка"]
plot = go.Figure()
plot.add_heatmap(x=labels, y=labels, z=values, colorscale="RdBu",
                 zmin=-1, zmax=1, colorbar_title="r", texttemplate="%{z:.2f}",
                 textfont_size=18, hovertemplate="%{x}<br>%{y}<br>r = %{z:.4f}<extra></extra>")
plot.update_yaxes(autorange="reversed", automargin=True)
plot.update_xaxes(automargin=True)
plot.update_layout(title=title)
save_html(plot, "06_corr.html")


def draw_ecdf(data, labels, left, right):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    for i in range(3):
        name = labels[i]
        x = np.sort(data[name])
        n = len(x)
        xs = [left]
        ys = [0]
        for j in range(n):
            if j == n - 1 or x[j] != x[j + 1]:
                xs.append(x[j])
                ys.append((j + 1) / n)
        xs.append(right)
        ys.append(1)
        m = np.median(x)
        label = f"{name} ({m:.3f})".replace(".", ",")
        ax.step(xs, ys, where="post", label=label, color=colors[i], lw=2)
        ax.plot(m, 0.5, "o", ms=5, color=colors[i], markeredgecolor="white", zorder=5)
        before = 0
        after = 0
        for value in x:
            if value < m:
                before += 1
            if value <= m:
                after += 1
        out.write(f"{name} медиана {m} доли до и включая медиану {before / n} {after / n}\n")
    ax.set(xlim=(left, right), ylim=(-0.03, 1.03), ylabel="Накопленная доля")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False,
              title="Медианы в скобках", fontsize=11, title_fontsize=10)
    return ax


out.write("\nМедианы и накопленные доли\n")
ax = draw_ecdf(samples, letters, -4, 4)
ax.set(title="Эмпирические функции распределения A, B и C", xlabel="Значение")
save_plot("07_samples.png")

ax = draw_ecdf(groups, names, 0.5, 7.2)
ax.axvline(4, color="gray", ls=":", lw=1.5, zorder=1)
ax.set(title="Распределение длины лепестка по видам", xlabel=length)
save_plot("08_iris.png")

rows = []
for name in names:
    x = groups[name]
    count = 0
    for value in x:
        if value <= 4:
            count += 1
    rows.append([name, len(x), count, count / len(x)])
shares = pd.DataFrame(rows, columns=["species", "n", "count_le_4", "share_le_4"])
out.write("\nДлина лепестка до 4 см включительно\n")
out.write(shares.to_string(index=False) + "\n")
save_table(shares, "shares.csv")


out.write("\n4. Размеры лепестка, встречающиеся у разных видов, см\n")
sizes = []
common = []
for i in range(len(iris)):
    size = [iris["petal_length"][i], iris["petal_width"][i]]
    if size in sizes:
        j = sizes.index(size)
        if species[i] != species[j] and size not in common:
            common.append(size)
            out.write(f"{size[0]} {size[1]}\n")
    sizes.append(size)


x = groups["versicolor"]
rows = []
for i in range(1000):
    sample = rng.choice(x, size=len(x), replace=True)
    rows.append([np.mean(sample), np.median(sample)])

boot = pd.DataFrame(rows, columns=["mean", "median"])
save_table(boot, "bootstrap.csv")
out.write("\n5. Бутстреп для versicolor, 1000 выборок\n")
out.write(f"Исходные среднее и медиана {np.mean(x)} {np.median(x)}\n")
out.write(str(boot.describe()) + "\n")
out.write("Отношение стандартных отклонений " + str(boot["median"].std() / boot["mean"].std()) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
titles = ["Среднее", "Медиана"]
original = [np.mean(x), np.median(x)]
step = 0.05
left = boot.to_numpy().min() - 1.5 * step
right = boot.to_numpy().max() + 2.5 * step
edges = np.arange(left, right, step)
columns = ["mean", "median"]
for i in range(2):
    name = columns[i]
    ax = axes[i]
    ax.hist(boot[name], bins=edges, color=colors[i], edgecolor="white")
    label = f"{original[i]:.2f}".replace(".", ",")
    ax.axvline(original[i], color="black", ls="--", lw=2)
    ax.set_title(titles[i] + " (пунктир — " + label + " см)")
    ax.set_xlabel(length)
    ax.margins(y=0.1)
axes[0].set_ylabel("Число выборок")
fig.suptitle("Оценки длины лепестка versicolor по 1000 бутстреп-выборкам")
fig.tight_layout()
save_plot("09_bootstrap.png")
out.close()
