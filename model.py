"""Онлайн-ансамбль для раннего обнаружения приближающейся волны землетрясения."""

from pathlib import Path
from typing import Dict, Any, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold


class Model:
    threshold: float

    def __init__(self) -> None:
        self.threshold = 0.70
        self.weights: Tuple[float, float] = (0.40, 0.60)  
        self.feature_cols: List[str] = [
            't_sec',
            'num_avail',
            'log_max_rms1',
            'log_max2_rms1',
            'ratio_max2_max1',
            'log_max_rms3',
            'log_mean_rms1',
            'log_mean_rms3',
            'n_trig_001',
            'n_trig_002',
            'n_trig_005',
            'n_trig_010',
            'dist_to_max',
            'min_dist',
            'log_dist_weighted_max',
            'log_near_max_rms1',
            'log_cum_max_rms1',
            'log_cum_max_rms3',
            'cum_n_trig_001',
            'delta_max_rms1_1s',
            'log_growth_ratio',
        ]
        self.lr_model: Pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000, random_state=42))
        ])
        self.gb_model: Pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
            ('clf', HistGradientBoostingClassifier(max_iter=120, max_depth=6, min_samples_leaf=25, random_state=42))
        ])
        self.candidate_states: Dict[str, Dict[str, Any]] = {}
        self.last_p_lr: float = 0.0
        self.last_p_gb: float = 0.0

    @staticmethod
    def _extract_features_batch(df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        if 't_sec' in data.columns and 'episode_id' in data.columns:
            data = data.sort_values(['episode_id', 't_sec']).reset_index(drop=True)

        rms1_cols = [f's{i}_rms1_g' for i in range(8)]
        rms3_cols = [f's{i}_rms3_g' for i in range(8)]
        avail_cols = [f's{i}_available' for i in range(8)]
        dlat_cols = [f's{i}_dlat_km' for i in range(8)]
        dlon_cols = [f's{i}_dlon_km' for i in range(8)]

        n_rows = len(data)
        dist_mat = np.zeros((n_rows, 8), dtype=np.float32)
        rms1_mat = np.zeros((n_rows, 8), dtype=np.float32)
        rms3_mat = np.zeros((n_rows, 8), dtype=np.float32)
        avail_mat = np.zeros((n_rows, 8), dtype=np.float32)

        for i in range(8):
            dlat = data[dlat_cols[i]].fillna(0.0).values
            dlon = data[dlon_cols[i]].fillna(0.0).values
            dist_mat[:, i] = np.sqrt(dlat**2 + dlon**2)

            av = (data[avail_cols[i]].fillna(0).values == 1) & (~data[rms1_cols[i]].isna().values)
            avail_mat[:, i] = av.astype(np.float32)
            r1 = data[rms1_cols[i]].fillna(0.0).values
            r3 = data[rms3_cols[i]].fillna(0.0).values
            rms1_mat[:, i] = np.where(av, r1, 0.0)
            rms3_mat[:, i] = np.where(av, r3, 0.0)

        num_avail = np.sum(avail_mat, axis=1)
        sorted_rms1 = np.sort(rms1_mat, axis=1)
        max_rms1 = sorted_rms1[:, -1]
        max2_rms1 = sorted_rms1[:, -2]

        max_rms3 = np.max(rms3_mat, axis=1)
        mean_rms1 = np.sum(rms1_mat, axis=1) / np.maximum(num_avail, 1.0)
        mean_rms3 = np.sum(rms3_mat, axis=1) / np.maximum(num_avail, 1.0)

        log_max_rms1 = np.log10(np.clip(max_rms1, 1e-7, None))
        log_max2_rms1 = np.log10(np.clip(max2_rms1, 1e-7, None))
        log_max_rms3 = np.log10(np.clip(max_rms3, 1e-7, None))
        log_mean_rms1 = np.log10(np.clip(mean_rms1, 1e-7, None))
        log_mean_rms3 = np.log10(np.clip(mean_rms3, 1e-7, None))

        ratio_max2_max1 = max2_rms1 / (max_rms1 + 1e-7)

        n_trig_001 = np.sum(rms1_mat >= 0.001, axis=1)
        n_trig_002 = np.sum(rms1_mat >= 0.002, axis=1)
        n_trig_005 = np.sum(rms1_mat >= 0.005, axis=1)
        n_trig_010 = np.sum(rms1_mat >= 0.010, axis=1)

        max_idx = np.argmax(rms1_mat, axis=1)
        dist_to_max = dist_mat[np.arange(n_rows), max_idx]

        avail_dist = np.where(avail_mat == 1, dist_mat, 1e5)
        min_dist_val = np.min(avail_dist, axis=1)
        min_dist = np.where(min_dist_val > 1e4, 0.0, min_dist_val)

        dist_weighted = rms1_mat / (dist_mat + 5.0)
        log_dist_weighted_max = np.log10(np.clip(np.max(dist_weighted, axis=1), 1e-7, None))

        near_rms = np.where(dist_mat < 20.0, rms1_mat, 0.0)
        log_near_max_rms1 = np.log10(np.clip(np.max(near_rms, axis=1), 1e-7, None))

        feat_df = pd.DataFrame({
            'episode_id': data['episode_id'],
            't_sec': data['t_sec'],
            'num_avail': num_avail,
            'max_rms1': max_rms1,
            'max_rms3': max_rms3,
            'log_max_rms1': log_max_rms1,
            'log_max2_rms1': log_max2_rms1,
            'ratio_max2_max1': ratio_max2_max1,
            'log_max_rms3': log_max_rms3,
            'log_mean_rms1': log_mean_rms1,
            'log_mean_rms3': log_mean_rms3,
            'n_trig_001': n_trig_001,
            'n_trig_002': n_trig_002,
            'n_trig_005': n_trig_005,
            'n_trig_010': n_trig_010,
            'dist_to_max': dist_to_max,
            'min_dist': min_dist,
            'log_dist_weighted_max': log_dist_weighted_max,
            'log_near_max_rms1': log_near_max_rms1,
        })

        grp = feat_df.groupby('episode_id', sort=False)
        feat_df['cum_max_rms1'] = grp['max_rms1'].cummax()
        feat_df['log_cum_max_rms1'] = np.log10(np.clip(feat_df['cum_max_rms1'], 1e-7, None))
        feat_df['cum_max_rms3'] = grp['max_rms3'].cummax()
        feat_df['log_cum_max_rms3'] = np.log10(np.clip(feat_df['cum_max_rms3'], 1e-7, None))
        feat_df['cum_n_trig_001'] = grp['n_trig_001'].cummax()

        prev_max_rms1 = grp['max_rms1'].shift(1).fillna(0.0)
        feat_df['delta_max_rms1_1s'] = feat_df['max_rms1'] - prev_max_rms1
        feat_df['log_growth_ratio'] = feat_df['log_max_rms1'] - np.log10(np.clip(prev_max_rms1, 1e-7, None))

        feat_df.drop(columns=['max_rms1', 'max_rms3', 'cum_max_rms1', 'cum_max_rms3'], inplace=True)
        return feat_df

    def _extract_features_single(self, candidate_id: str, row: pd.DataFrame) -> np.ndarray:
        t_sec = float(row['t_sec'].values[0]) if 't_sec' in row.columns else 0.0

        rms1_arr = np.zeros(8, dtype=np.float32)
        rms3_arr = np.zeros(8, dtype=np.float32)
        dist_arr = np.zeros(8, dtype=np.float32)
        avail_arr = np.zeros(8, dtype=np.float32)

        for i in range(8):
            dlat = float(row[f's{i}_dlat_km'].values[0]) if pd.notna(row[f's{i}_dlat_km'].values[0]) else 0.0
            dlon = float(row[f's{i}_dlon_km'].values[0]) if pd.notna(row[f's{i}_dlon_km'].values[0]) else 0.0
            dist_arr[i] = np.sqrt(dlat**2 + dlon**2)

            av = (row[f's{i}_available'].values[0] == 1) if pd.notna(row[f's{i}_available'].values[0]) else False
            r1 = float(row[f's{i}_rms1_g'].values[0]) if pd.notna(row[f's{i}_rms1_g'].values[0]) else 0.0
            r3 = float(row[f's{i}_rms3_g'].values[0]) if pd.notna(row[f's{i}_rms3_g'].values[0]) else 0.0

            if av and pd.notna(row[f's{i}_rms1_g'].values[0]):
                avail_arr[i] = 1.0
                rms1_arr[i] = r1
                rms3_arr[i] = r3

        num_avail = np.sum(avail_arr)
        sorted_rms1 = np.sort(rms1_arr)
        max_rms1 = sorted_rms1[-1]
        max2_rms1 = sorted_rms1[-2]
        max_rms3 = np.max(rms3_arr)
        mean_rms1 = np.sum(rms1_arr) / max(num_avail, 1.0)
        mean_rms3 = np.sum(rms3_arr) / max(num_avail, 1.0)

        log_max_rms1 = np.log10(np.clip(max_rms1, 1e-7, None))
        log_max2_rms1 = np.log10(np.clip(max2_rms1, 1e-7, None))
        log_max_rms3 = np.log10(np.clip(max_rms3, 1e-7, None))
        log_mean_rms1 = np.log10(np.clip(mean_rms1, 1e-7, None))
        log_mean_rms3 = np.log10(np.clip(mean_rms3, 1e-7, None))

        ratio_max2_max1 = max2_rms1 / (max_rms1 + 1e-7)

        n_trig_001 = np.sum(rms1_arr >= 0.001)
        n_trig_002 = np.sum(rms1_arr >= 0.002)
        n_trig_005 = np.sum(rms1_arr >= 0.005)
        n_trig_010 = np.sum(rms1_arr >= 0.010)

        max_idx = np.argmax(rms1_arr)
        dist_to_max = dist_arr[max_idx]

        avail_dist = np.where(avail_arr == 1, dist_arr, 1e5)
        min_d = np.min(avail_dist)
        min_dist = 0.0 if min_d > 1e4 else min_d

        dist_weighted = rms1_arr / (dist_arr + 5.0)
        log_dist_weighted_max = np.log10(np.clip(np.max(dist_weighted), 1e-7, None))

        near_rms = np.where(dist_arr < 20.0, rms1_arr, 0.0)
        log_near_max_rms1 = np.log10(np.clip(np.max(near_rms), 1e-7, None))

        if candidate_id not in self.candidate_states:
            cum_max_rms1 = max_rms1
            cum_max_rms3 = max_rms3
            cum_n_trig_001 = n_trig_001
            prev_max_rms1 = 0.0
            delta_max_rms1_1s = max_rms1
            log_growth_ratio = log_max_rms1 - np.log10(1e-7)
        else:
            st = self.candidate_states[candidate_id]
            cum_max_rms1 = max(st['cum_max_rms1'], max_rms1)
            cum_max_rms3 = max(st['cum_max_rms3'], max_rms3)
            cum_n_trig_001 = max(st['cum_n_trig_001'], n_trig_001)
            prev_max_rms1 = st['prev_max_rms1']
            delta_max_rms1_1s = max_rms1 - prev_max_rms1
            log_growth_ratio = log_max_rms1 - np.log10(np.clip(prev_max_rms1, 1e-7, None))

        self.candidate_states[candidate_id] = {
            'cum_max_rms1': cum_max_rms1,
            'cum_max_rms3': cum_max_rms3,
            'cum_n_trig_001': cum_n_trig_001,
            'prev_max_rms1': max_rms1,
        }

        log_cum_max_rms1 = np.log10(np.clip(cum_max_rms1, 1e-7, None))
        log_cum_max_rms3 = np.log10(np.clip(cum_max_rms3, 1e-7, None))

        feat_vector = np.array([[
            t_sec,
            num_avail,
            log_max_rms1,
            log_max2_rms1,
            ratio_max2_max1,
            log_max_rms3,
            log_mean_rms1,
            log_mean_rms3,
            n_trig_001,
            n_trig_002,
            n_trig_005,
            n_trig_010,
            dist_to_max,
            min_dist,
            log_dist_weighted_max,
            log_near_max_rms1,
            log_cum_max_rms1,
            log_cum_max_rms3,
            cum_n_trig_001,
            delta_max_rms1_1s,
            log_growth_ratio,
        ]], dtype=np.float32)

        return feat_vector

    def fit(
        self,
        event_snapshots: pd.DataFrame,
        event_outcomes: pd.DataFrame,
        stream_snapshots: pd.DataFrame,
        stream_outcomes: pd.DataFrame,
        stream_windows: pd.DataFrame,
    ) -> None:
        """Обучение ансамбля и подбор порога на обучающей выборке с GroupKFold."""
        stream_feat = self._extract_features_batch(stream_snapshots)
        stream_labeled = pd.merge(
            stream_feat,
            stream_outcomes[['episode_id', 'window_id', 'label', 'onset_after_trigger_s']],
            on='episode_id'
        )

        event_feat = self._extract_features_batch(event_snapshots)
        event_labeled = pd.merge(
            event_feat,
            event_outcomes[['episode_id', 'label', 'onset_after_trigger_s']],
            on='episode_id'
        )

        windows = stream_labeled['window_id'].values
        gkf = GroupKFold(n_splits=4)

        oof_lr = np.zeros(len(stream_labeled))
        oof_gb = np.zeros(len(stream_labeled))

        for tr_idx, val_idx in gkf.split(stream_labeled, groups=windows):
            tr_stream_fold = stream_labeled.iloc[tr_idx]
            val_stream_fold = stream_labeled.iloc[val_idx]

            tr_combined = pd.concat([tr_stream_fold, event_labeled], ignore_index=True)

            X_tr = tr_combined[self.feature_cols].values
            y_tr = tr_combined['label'].values
            X_val = val_stream_fold[self.feature_cols].values

            fold_lr = Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
                ('scaler', StandardScaler()),
                ('clf', LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000, random_state=42))
            ])
            fold_gb = Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
                ('clf', HistGradientBoostingClassifier(max_iter=120, max_depth=6, min_samples_leaf=25, random_state=42))
            ])

            fold_lr.fit(X_tr, y_tr)
            fold_gb.fit(X_tr, y_tr)

            oof_lr[val_idx] = fold_lr.predict_proba(X_val)[:, 1]
            oof_gb[val_idx] = fold_gb.predict_proba(X_val)[:, 1]

        oof_ensemble = self.weights[0] * oof_lr + self.weights[1] * oof_gb

        outcomes_dict = stream_outcomes.set_index('episode_id')
        n_warnable = ((stream_outcomes['label'] == 1) & (stream_outcomes['onset_after_trigger_s'] >= 3.0)).sum()

        best_f1 = -1.0
        best_th = 0.70

        for th in np.arange(0.40, 0.85, 0.05):
            df_pred = stream_labeled[['episode_id', 't_sec']].copy()
            df_pred['prob'] = oof_ensemble
            above = df_pred[df_pred['prob'] >= th]
            alarms = above.groupby('episode_id')['t_sec'].min().to_dict() if len(above) > 0 else {}

            tp = 0
            untimely = 0
            fp = 0

            for ep_id, row in outcomes_dict.iterrows():
                lbl = row['label']
                ons = row['onset_after_trigger_s']
                if ep_id in alarms:
                    t_al = alarms[ep_id]
                    if lbl == 0:
                        fp += 1
                    else:
                        if pd.notna(ons) and (t_al <= ons - 3.0):
                            tp += 1
                        else:
                            untimely += 1

            total_alarms = tp + untimely + fp
            rec_warn = tp / n_warnable if n_warnable > 0 else 0.0
            prec = tp / total_alarms if total_alarms > 0 else 0.0
            f1 = 2 * prec * rec_warn / (prec + rec_warn) if (prec + rec_warn) > 0 else 0.0

            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)

        self.threshold = best_th

        full_train = pd.concat([stream_labeled, event_labeled], ignore_index=True)
        X_full = full_train[self.feature_cols].values
        y_full = full_train['label'].values

        self.lr_model.fit(X_full, y_full)
        self.gb_model.fit(X_full, y_full)
        self.candidate_states.clear()

    def reset(self) -> None:
        """Сброс накопленного состояния кандидатов перед новым независимым интервалом."""
        self.candidate_states.clear()

    def update(self, candidate_id: str, row: pd.DataFrame) -> float:
        """Обработка одного потокового шага кандидата; возвращает вероятность в [0, 1].

        row содержит признаки текущего шага, включая t_sec. Одинаковый
        candidate_id передаётся на последующих шагах того же кандидата.
        """
        feat_vector = self._extract_features_single(candidate_id, row)
        p_lr = float(self.lr_model.predict_proba(feat_vector)[0, 1])
        p_gb = float(self.gb_model.predict_proba(feat_vector)[0, 1])
        self.last_p_lr = p_lr
        self.last_p_gb = p_gb
        p_ens = float(self.weights[0] * p_lr + self.weights[1] * p_gb)
        return p_ens

    def save(self, path: Path) -> None:
        """Сохранение модели, предобработки и порога в один файл."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            'threshold': self.threshold,
            'weights': self.weights,
            'feature_cols': self.feature_cols,
            'lr_model': self.lr_model,
            'gb_model': self.gb_model,
        }
        joblib.dump(state, path)

    @classmethod
    def load(cls, path: Path) -> "Model":
        """Загрузка обученного состояния модели из файла."""
        path = Path(path)
        state = joblib.load(path)
        model = cls()
        model.threshold = float(state['threshold'])
        model.weights = state['weights']
        model.feature_cols = state['feature_cols']
        model.lr_model = state['lr_model']
        model.gb_model = state['gb_model']
        model.candidate_states = {}
        return model
