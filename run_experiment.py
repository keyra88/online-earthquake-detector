from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import Model


def evaluate_system(
    alerts_dict: dict,
    outcomes_df: pd.DataFrame
) -> dict:
    outcomes = outcomes_df.set_index('episode_id')
    n_total = len(outcomes)
    n_pos = (outcomes['label'] == 1).sum()
    n_neg = (outcomes['label'] == 0).sum()
    warnable_pos = ((outcomes['label'] == 1) & (outcomes['onset_after_trigger_s'] >= 3.0)).sum()
    blind_pos = ((outcomes['label'] == 1) & (outcomes['onset_after_trigger_s'] < 3.0)).sum()

    tp = 0
    untimely = 0
    fp = 0

    for ep_id, row in outcomes.iterrows():
        lbl = int(row['label'])
        ons = row['onset_after_trigger_s']
        if ep_id in alerts_dict:
            t_alarm = alerts_dict[ep_id]
            if lbl == 0:
                fp += 1
            else:
                if pd.notna(ons) and (t_alarm <= ons - 3.0):
                    tp += 1
                else:
                    untimely += 1

    total_alerts = tp + untimely + fp
    missed_warnable = warnable_pos - tp
    warnable_recall = tp / warnable_pos if warnable_pos > 0 else 0.0
    raw_recall = tp / n_pos if n_pos > 0 else 0.0
    max_possible_raw_recall = warnable_pos / n_pos if n_pos > 0 else 0.0
    precision = tp / total_alerts if total_alerts > 0 else 0.0
    f1 = 2 * precision * warnable_recall / (precision + warnable_recall) if (precision + warnable_recall) > 0 else 0.0

    return {
        'total_episodes': n_total,
        'positives': n_pos,
        'negatives': n_neg,
        'warnable_positives': warnable_pos,
        'blind_positives': blind_pos,
        'total_alerts': total_alerts,
        'TP': tp,
        'untimely': untimely,
        'FP': fp,
        'missed_warnable': missed_warnable,
        'warnable_recall': warnable_recall,
        'raw_recall': raw_recall,
        'max_possible_raw_recall': max_possible_raw_recall,
        'precision': precision,
        'f1': f1,
    }


def compute_alerts_from_preds(
    pred_df: pd.DataFrame,
    threshold: float,
    prob_col: str = 'p_ens'
) -> dict:
    above = pred_df[pred_df[prob_col] >= threshold]
    if len(above) == 0:
        return {}
    return above.groupby('episode_id')['t_sec'].min().to_dict()


def generate_plots(
    pred_history_df: pd.DataFrame,
    model: Model,
    test_outcomes: pd.DataFrame,
    output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = np.arange(0.30, 0.86, 0.05)

    configs = [
        ('Взвешенный ансамбль (Soft Voting)', 'p_ens', '#1f77b4', '-'),
        ('Градиентный бустинг (HGB)', 'p_gb', '#2ca02c', '--'),
        ('Логистическая регрессия (LR)', 'p_lr', '#d62728', '-.'),
    ]

    curve_data = {name: {'th': [], 'rec': [], 'prec': [], 'f1': [], 'fp': []} for name, _, _, _ in configs}

    for name, p_col, _, _ in configs:
        for th in thresholds:
            al = compute_alerts_from_preds(pred_history_df, th, prob_col=p_col)
            res = evaluate_system(al, test_outcomes)
            curve_data[name]['th'].append(th)
            curve_data[name]['rec'].append(res['warnable_recall'])
            curve_data[name]['prec'].append(res['precision'])
            curve_data[name]['f1'].append(res['f1'])
            curve_data[name]['fp'].append(res['FP'])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    metrics_info = [
        ('rec', 'Эффективная полнота (Warnable Recall)'),
        ('prec', 'Точность (Precision)'),
        ('f1', 'F1-мера (Warnable F1)')
    ]
    for idx, (metric_key, metric_title) in enumerate(metrics_info):
        ax = axes[idx]
        for name, _, color, ls in configs:
            ax.plot(curve_data[name]['th'], curve_data[name][metric_key],
                    label=name, color=color, linestyle=ls, linewidth=2, marker='o', markersize=4)
        ax.axvline(model.threshold, color='black', linestyle=':', label=f'Выбранный порог: {model.threshold:.2f}')
        ax.set_title(metric_title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Порог принятия решений', fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.6)
        if idx == 0:
            ax.set_ylabel('Значение метрики', fontsize=11)
        if idx == 2:
            ax.legend(fontsize=9, loc='upper right')

    plt.suptitle('Сравнение моделей при различных порогах на непрерывном тестовом потоке', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'threshold_vs_metrics.png', dpi=200, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, _, color, ls in configs:
        ax.plot(curve_data[name]['fp'], curve_data[name]['rec'],
                label=name, color=color, linestyle=ls, linewidth=2, marker='s', markersize=5)

    ens_alerts = compute_alerts_from_preds(pred_history_df, model.threshold, prob_col='p_ens')
    ens_res = evaluate_system(ens_alerts, test_outcomes)
    ax.scatter([ens_res['FP']], [ens_res['warnable_recall']], color='#1f77b4', s=120, zorder=5,
               edgecolors='black', label=f'Рабочая точка ансамбля (порог={model.threshold:.2f})')

    ax.set_title('Компромисс: полнота предупреждений vs число ложных тревог', fontsize=12, fontweight='bold')
    ax.set_xlabel('Число ложных тревог на спокойных периодах (FP)', fontsize=11)
    ax.set_ylabel('Эффективная полнота предупреждений (Warnable Recall)', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(output_dir / 'tradeoff_recall_fp.png', dpi=200, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bar_width = 0.25
    x = np.arange(4)
    model_labels = [
        f'Ансамбль (порог={model.threshold:.2f})',
        f'Бустинг HGB (порог={model.threshold:.2f})',
        f'Логистическая регрессия (порог={model.threshold:.2f})'
    ]
    eval_list = [
        evaluate_system(compute_alerts_from_preds(pred_history_df, model.threshold, 'p_ens'), test_outcomes),
        evaluate_system(compute_alerts_from_preds(pred_history_df, model.threshold, 'p_gb'), test_outcomes),
        evaluate_system(compute_alerts_from_preds(pred_history_df, model.threshold, 'p_lr'), test_outcomes),
    ]

    for i, (m_lbl, ev, col) in enumerate(zip(model_labels, eval_list, ['#1f77b4', '#2ca02c', '#d62728'])):
        vals = [ev['TP'], ev['untimely'], ev['FP'], ev['missed_warnable']]
        ax.bar(x + i * bar_width, vals, width=bar_width, label=m_lbl, color=col, alpha=0.85, edgecolor='black')

    ax.set_xticks(x + bar_width)
    ax.set_xticklabels(['Своевременные (TP)', 'Опоздавшие / поздние', 'Ложные тревоги (FP)', 'Пропущенные (FN)'], fontsize=9.5)
    ax.set_title(f'Структура исходов по типам моделей (порог = {model.threshold:.2f})', fontsize=12, fontweight='bold')
    ax.set_ylabel('Количество случаев', fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_breakdown.png', dpi=200, bbox_inches='tight')
    plt.close()

    outcomes_indexed = test_outcomes.set_index('episode_id')
    models_alerts = [
        ('Ансамбль (Soft Voting)', compute_alerts_from_preds(pred_history_df, model.threshold, 'p_ens')),
        ('Градиентный бустинг', compute_alerts_from_preds(pred_history_df, model.threshold, 'p_gb')),
        ('Логистическая регрессия', compute_alerts_from_preds(pred_history_df, model.threshold, 'p_lr')),
    ]

    lead_times_by_model = []
    labels_with_tp = []
    for m_name, al in models_alerts:
        lts = []
        for cid, t_alarm in al.items():
            if cid in outcomes_indexed.index and outcomes_indexed.loc[cid, 'label'] == 1:
                ons = outcomes_indexed.loc[cid, 'onset_after_trigger_s']
                if pd.notna(ons) and t_alarm <= ons - 3.0:
                    lts.append(float(ons - t_alarm))
        lead_times_by_model.append(lts)
        labels_with_tp.append(f"{m_name}\n({len(lts)} TP)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    plot_colors = ['#1f77b4', '#2ca02c', '#d62728']

    bplot = ax1.boxplot(lead_times_by_model, tick_labels=labels_with_tp, patch_artist=True, widths=0.45,
                        medianprops=dict(color='black', linewidth=2),
                        boxprops=dict(linewidth=1.2),
                        whiskerprops=dict(linewidth=1.2),
                        capprops=dict(linewidth=1.2))

    for patch, col in zip(bplot['boxes'], plot_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)

    np.random.seed(42)
    for i, d in enumerate(lead_times_by_model):
        if len(d) > 0:
            jitter = np.random.normal(0, 0.04, size=len(d))
            ax1.scatter(np.ones(len(d)) * (i + 1) + jitter, d, color=plot_colors[i], edgecolors='black', s=55, zorder=4, alpha=0.9)

    ax1.axhline(3.0, color='red', linestyle='--', linewidth=1.5, label='Минимальный порог своевременности (3 с)')
    ax1.set_title('Заблаговременность предупреждений (Lead Time: onset - t_alarm)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Запас времени до сильной тряски (секунды)', fontsize=11)
    ax1.grid(axis='y', linestyle='--', alpha=0.6)
    ax1.legend(loc='upper right', fontsize=9.5)

    for (m_name, _), lts, col, ls in zip(models_alerts, lead_times_by_model, plot_colors, ['-', '--', '-.']):
        if len(lts) > 0:
            margins = [x - 3.0 for x in lts]
            sorted_m = np.sort(margins)
            yvals = np.arange(1, len(sorted_m) + 1) / len(sorted_m)
            med = np.median(margins)
            ax2.step(sorted_m, yvals, label=f"{m_name} (медиана = {med:.1f} с)", color=col, linestyle=ls, linewidth=2.2, where='post')
            ax2.scatter(sorted_m, yvals, color=col, s=35, zorder=3)

    ax2.set_title('Эмпирическая функция распределения (ECDF) запаса времени сверх нормы', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Запас времени сверх дедлайна (onset - 3 - t_alarm), секунды', fontsize=11)
    ax2.set_ylabel('Доля своевременных предупреждений', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='lower right', fontsize=9.5)

    plt.suptitle('Анализ заблаговременности (Lead Time) своевременных предупреждений на тесте', fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_dir / 'lead_time_distribution.png', dpi=200, bbox_inches='tight')
    plt.close()

    print(f"Все графики успешно сохранены в директорию '{output_dir}'.", flush=True)


def main() -> None:
    ev_snap = pd.read_csv('data/train_snapshots.csv')
    ev_out = pd.read_csv('data/train_outcomes.csv')
    cont_snap = pd.read_csv('data/continuous_train_snapshots.csv')
    cont_out = pd.read_csv('data/continuous_train_outcomes.csv')
    cont_win = pd.read_csv('data/continuous_train_windows.csv')

    model = Model()
    model.fit(ev_snap, ev_out, cont_snap, cont_out, cont_win)

    model_path = Path('model.joblib')
    model.save(model_path)
    loaded_model = Model.load(model_path)

    stream_path = Path('data/continuous_test_stream.csv')
    stream_df = pd.read_csv(stream_path)

    alerts_dict = {}
    latencies = []
    pred_history = []

    n_rows = len(stream_df)
    for idx in range(n_rows):
        row = stream_df.iloc[idx:idx+1]
        msg_type = row['message_type'].values[0]

        if msg_type == 'window_start':
            loaded_model.reset()
        elif msg_type == 'observation':
            candidate_id = row['episode_id'].values[0]
            t_sec = float(row['t_sec'].values[0])

            t0 = time.perf_counter()
            score = loaded_model.update(candidate_id, row)
            latencies.append(time.perf_counter() - t0)

            pred_history.append({
                'episode_id': candidate_id,
                't_sec': t_sec,
                'p_ens': score,
                'p_lr': loaded_model.last_p_lr,
                'p_gb': loaded_model.last_p_gb,
            })

            if score >= loaded_model.threshold and candidate_id not in alerts_dict:
                alerts_dict[candidate_id] = t_sec

        elif msg_type == 'window_end':
            pass

    alerts_df = pd.DataFrame([
        {'episode_id': ep_id, 't_sec': int(t_sec)}
        for ep_id, t_sec in sorted(alerts_dict.items(), key=lambda x: x[1])
    ])
    alerts_path = Path('alerts.csv')
    alerts_df.to_csv(alerts_path, index=False)
    
    test_outcomes = pd.read_csv('data/continuous_test_outcomes.csv')
    res = evaluate_system(alerts_dict, test_outcomes)

    print("Итоговая оценка системы:")
    print('\n')
    print(f"Всего эпизодов:                      {res['total_episodes']}")
    print(f"- Спокойные (label=0):               {res['negatives']}")
    print(f"- Землетрясения (label=1):           {res['positives']}")
    print(f"    Слепая зона (onset < 3 с):       {res['blind_positives']} (физически непредупреждаемые)")
    print(f"    Предупреждаемые (onset >= 3 с):  {res['warnable_positives']}")
    print('\n')
    print(f"Всего отправлено предупреждений:      {res['total_alerts']}")
    print(f"  - Своевременные тревоги (TP):       {res['TP']}")
    print(f"  - Запоздалые тревоги (Late):        {res['untimely']}")
    print(f"  - Ложные тревоги (FP):              {res['FP']}")
    print(f"  - Пропущенные землетрясения (FN):   {res['missed_warnable']}")
    print('\n')
    print(f"Эффективная полнота (Warnable Recall): {res['warnable_recall'] * 100:.1f}% ({res['TP']}/{res['warnable_positives']})")
    print(f"Сырая полнота (Raw Recall):            {res['raw_recall'] * 100:.1f}% (макс. возможная: {res['max_possible_raw_recall'] * 100:.1f}%)")
    print(f"Точность (Precision):                  {res['precision'] * 100:.1f}%")
    print(f"F1-мера (Warnable F1):                 {res['f1']:.3f}")
    print('\n')
    print(f"Вычислительная задержка одного вызова update() ({len(latencies)} измерений):")
    print(f"  - Средняя задержка:                  {np.mean(latencies)*1000:.3f} мс")
    print(f"  - Медианная задержка (p50):          {np.median(latencies)*1000:.3f} мс")
    print(f"  - 95-й процентиль (p95):             {np.percentile(latencies, 95)*1000:.3f} мс")
    print(f"  - 99-й процентиль (p99):             {np.percentile(latencies, 99)*1000:.3f} мс")
    print(f"  - Пропускная способность:            {1.0 / np.mean(latencies):.1f} обновлений / секунду")

    pred_history_df = pd.DataFrame(pred_history)
    generate_plots(pred_history_df, loaded_model, test_outcomes, Path('plots'))

if __name__ == '__main__':
    main()
