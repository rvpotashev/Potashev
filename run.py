import argparse
import copy
import csv
import json
import os
import random
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from model import SmallCNN


# Набор методов сравнения: базовый подход, Replay, EWC и совместное обучение.
METHODS_DEFAULT = ['baseline', 'replay200', 'replay500', 'replay1000', 'ewc1', 'ewc10', 'ewc100', 'joint']


# Фиксируем генераторы случайных чисел, чтобы запуск можно было воспроизвести.
def seed_all(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


# Сохраняем состояния генераторов: они нужны для корректного продолжения обучения из checkpoint.
def capture_rng():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


# Восстанавливаем случайные состояния после загрузки checkpoint.
def restore_rng(state):
    random.setstate(state['python'])

    np_state = state['numpy']
    if isinstance(np_state, list):
        np_state = tuple(np_state)
    if len(np_state) >= 2 and not isinstance(np_state[1], np.ndarray):
        np_state = tuple(
            np.asarray(v, dtype=np.uint32) if i == 1 else v
            for i, v in enumerate(np_state)
        )
    np.random.set_state(np_state)

    cpu_rng = torch.as_tensor(state['torch'], dtype=torch.uint8, device='cpu').contiguous()
    torch.set_rng_state(cpu_rng)

    if torch.cuda.is_available() and 'cuda' in state:
        cuda_states = []
        for rng in state['cuda']:
            cuda_states.append(
                torch.as_tensor(rng, dtype=torch.uint8, device='cpu').contiguous()
            )
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        else:
            torch.cuda.manual_seed_all(torch.initial_seed())


# Сначала записываем временный файл и только потом заменяем основной, чтобы не оставить битый checkpoint.
def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'), index=False)
    os.replace(path.with_suffix('.tmp'), path)


# Обёртка над CIFAR-10: позволяет работать только с выбранными индексами изображений.
class CIFARSubset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = [int(x) for x in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.base[self.indices[index]]


# Загружаем CIFAR-10 и отдельно формируем обучающую и валидационную выборки.
def load_data(root, val_fraction, split_seed):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    expected = [
        root / "cifar-10-batches-py" / "data_batch_1",
        root / "cifar-10-batches-py" / "data_batch_2",
        root / "cifar-10-batches-py" / "data_batch_3",
        root / "cifar-10-batches-py" / "data_batch_4",
        root / "cifar-10-batches-py" / "data_batch_5",
        root / "cifar-10-batches-py" / "test_batch",
        root / "cifar-10-batches-py" / "batches.meta",
    ]
    missing = [str(p) for p in expected if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "ERROR"
        )
    train = datasets.CIFAR10(root=str(root), train=True, download=False, transform=tf)
    test = datasets.CIFAR10(root=str(root), train=False, download=False, transform=tf)
    targets = np.asarray(train.targets, dtype=np.int64)
    rng = np.random.default_rng(int(split_seed))
    train_ids, val_ids = [], []
    for cls in range(10):
        ids = np.where(targets == cls)[0].copy()
        rng.shuffle(ids)
        n_val = int(round(float(val_fraction) * len(ids)))
        val_ids.extend(ids[:n_val].tolist())
        train_ids.extend(ids[n_val:].tolist())
    return train, test, targets, np.asarray(train_ids), np.asarray(val_ids)


# Формируем группы изображений для пяти этапов; во втором эксперименте часть индексов распределяется между группами.
def make_stage_buckets(train_ids, targets, experiment, mix_seed, keep_fraction, order):

    buckets = {c: [] for c in range(10)}
    clean_names = {'clean', 'experiment_1'}
    mixed_names = {'mixed', 'mixed50', 'experiment_2'}
    if experiment in clean_names:
        for idx in train_ids:
            buckets[int(targets[idx])].append(int(idx))
        return buckets
    if experiment not in mixed_names:
        raise ValueError(f'Неизвестный эксперимент: {experiment}. Допустимы clean и mixed.')

    rng = np.random.default_rng(int(mix_seed))
    keep_fraction = float(keep_fraction)
    if not 0.0 <= keep_fraction <= 1.0:
        raise ValueError('mixed_keep_fraction должен находиться в диапазоне от 0 до 1.')

    for source_cls in range(10):
        ids = np.asarray([i for i in train_ids if int(targets[i]) == source_cls], dtype=np.int64)
        rng.shuffle(ids)
        n_keep = int(round(len(ids) * keep_fraction))
        buckets[source_cls].extend(ids[:n_keep].tolist())
        redistributed = ids[n_keep:]
        destinations = [c for c in range(10) if c != source_cls]
        
        chunks = np.array_split(redistributed, len(destinations))
        for destination, chunk in zip(destinations, chunks):
            buckets[destination].extend(chunk.astype(np.int64).tolist())

    for c in buckets:
        rng.shuffle(buckets[c])
    flat = [i for values in buckets.values() for i in values]
    if len(flat) != len(train_ids) or len(set(flat)) != len(flat):
        raise RuntimeError('Ошибка распределения: изображения потеряны или продублированы.')
    return buckets


# Для Replay собираем обучающий набор из текущих и сохранённых ранее примеров.
def balanced_replay_ids(stage_ids, replay_memory, seed):
    """Return a fixed-size pool with 50% current examples and 50% replay examples."""
    stage_ids = [int(x) for x in stage_ids]
    replay_memory = [int(x) for x in replay_memory]
    if not replay_memory:
        return stage_ids
    rng = np.random.default_rng(int(seed))
    n = len(stage_ids)
    n_old = n // 2
    n_new = n - n_old
    new_part = rng.choice(stage_ids, size=n_new, replace=(n_new > len(stage_ids))).tolist()
    old_part = rng.choice(replay_memory, size=n_old, replace=(n_old > len(replay_memory))).tolist()
    combined = new_part + old_part
    rng.shuffle(combined)
    return [int(x) for x in combined]


def pair_accuracy_from_classes(per_class, order, stage):
    out = {}
    for pair_index in range(stage):
        c1, c2 = int(order[2 * pair_index]), int(order[2 * pair_index + 1])
        r1 = per_class.get(str(c1), {}).get('recall')
        r2 = per_class.get(str(c2), {}).get('recall')
        if r1 is not None and r2 is not None:
            out[f'{c1}-{c2}'] = 100.0 * (float(r1) + float(r2)) / 2.0
    return out


# Единая настройка DataLoader для обучения и оценки.
def loader(dataset, batch_size, shuffle, workers, generator=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=False, generator=generator,
                      persistent_workers=(workers > 0))


def active_labels_for_indices(indices, targets):
    return sorted(set(int(targets[i]) for i in indices))


# Оцениваем модель только по классам, которые уже доступны на текущем этапе.
def evaluate(model, base_dataset, indices, active_labels, batch_size, workers, device,
             output_dir=None, tag='eval'):
    ds = CIFARSubset(base_dataset, indices)
    dl = loader(ds, batch_size, False, workers)
    allowed = set(int(x) for x in active_labels)
    mask = [c for c in range(10) if c not in allowed]
    confusion = np.zeros((10, 10), dtype=np.int64)
    all_true, all_pred = [], []
    model.eval()
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            if mask:
                logits[:, mask] = -1e9
            pred = logits.argmax(1)
            all_true.extend(y.cpu().numpy().astype(int).tolist())
            all_pred.extend(pred.cpu().numpy().astype(int).tolist())
            for yt, yp in zip(y.cpu().numpy(), pred.cpu().numpy()):
                confusion[int(yt), int(yp)] += 1
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    per_class = {}
    for c in active_labels:
        tp = int(confusion[c, c])
        support = int(confusion[c].sum())
        predicted = int(confusion[:, c].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[str(c)] = {
            'accuracy_recall': recall, 'precision': precision, 'recall': recall,
            'f1': f1, 'support': support, 'predicted_count': predicted
        }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / f'{tag}_confusion.npy', confusion)
        np.savez_compressed(output_dir / f'{tag}_predictions.npz',
                            y_true=np.asarray(all_true, dtype=np.int8),
                            y_pred=np.asarray(all_pred, dtype=np.int8),
                            indices=np.asarray(indices, dtype=np.int32))
        pd.DataFrame(confusion).to_csv(output_dir / f'{tag}_confusion.csv', index_label='true_class')
        with open(output_dir / f'{tag}_per_class.json', 'w', encoding='utf-8') as f:
            json.dump(per_class, f, ensure_ascii=False, indent=2)
    return correct / max(total, 1), per_class


# Один проход обучения: прямой проход, функция потерь, обратное распространение и шаг оптимизатора.
def train_epoch(model, dataset, optimizer, device, active_labels, batch_size, workers,
                ewc_state=None, ewc_lambda=0.0, max_steps=None):
    dl = loader(dataset, batch_size, True, workers)
    model.train()
    criterion = nn.CrossEntropyLoss()
    masked = [c for c in range(10) if c not in set(active_labels)]
    losses, seen_steps, correct, total, batch_records = [], 0, 0, 0, []
    for x, y in dl:
        if max_steps is not None and seen_steps >= max_steps:
            break
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if masked:
            logits[:, masked] = -1e9
        loss = criterion(logits, y)
        # При EWC добавляем штраф за сильное изменение параметров, важных для предыдущих этапов.
        if ewc_state is not None and ewc_lambda:
            penalty = torch.zeros((), device=device)
            for p, (ref, fisher) in zip(model.parameters(), ewc_state):
                penalty = penalty + (fisher * (p - ref).pow(2)).sum()
            loss = loss + (float(ewc_lambda) / 2.0) * penalty
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        with torch.no_grad():
            pred = logits.argmax(1)
            batch_correct = int((pred == y).sum().item())
            correct += batch_correct
            total += int(y.numel())
            batch_records.append({'batch': seen_steps + 1, 'loss': float(loss.detach().cpu()),
                                  'accuracy': batch_correct / max(int(y.numel()), 1),
                                  'examples': int(y.numel())})
        seen_steps += 1
    return (float(np.mean(losses)) if losses else float('nan'), seen_steps,
            correct / max(total, 1), batch_records)


# Приближённо оцениваем важность параметров по диагонали матрицы Фишера для метода EWC.
def fisher_diag(model, dataset, device, batch_size, workers, active_labels, max_batches):
    dl = loader(dataset, batch_size, False, workers)
    fisher = [torch.zeros_like(p, device=device) for p in model.parameters()]
    masked = [c for c in range(10) if c not in set(active_labels)]
    model.eval()
    count = 0
    for batch_idx, (x, y) in enumerate(dl):
        if batch_idx >= int(max_batches):
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        if masked:
            logits[:, masked] = -1e9
        nn.functional.cross_entropy(logits, y).backward()
        for f, p in zip(fisher, model.parameters()):
            if p.grad is not None:
                f.add_(p.grad.detach().pow(2))
        count += 1
    return [f / max(count, 1) for f in fisher]


def get_ewc_lambda(method):
    return float(method[3:]) if method.startswith('ewc') else 0.0


def run_key(experiment, seed, order_name, method):
    return f'{experiment}__{method}__{order_name}__seed{seed}'


# Полный запуск одного сочетания эксперимента, порядка классов, seed и метода обучения.
def run_one(cfg, experiment, seed, order_name, order, method, train, test,
            targets, train_ids, val_ids, output_root, device):
    key = run_key(experiment, seed, order_name, method)
    run_dir = Path(output_root) / 'runs' / key
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / 'checkpoint_last.pt'
    batch_size = int(cfg['batch_size'])
    workers = int(cfg['num_workers'])
    epochs = int(cfg['epochs'])
    seed_all(int(seed))

    buckets = make_stage_buckets(train_ids, targets, experiment,
                                 int(cfg['mix_seed']) + int(seed),
                                 float(cfg['mixed_keep_fraction']), order)
    stage_indices = []
    for stage_idx in range(5):
        pair_buckets = buckets[order[2*stage_idx]] + buckets[order[2*stage_idx+1]]
        labels_available = set(int(c) for c in order[:2*stage_idx+2])
        if experiment in ('experiment_2', 'mixed50', 'mixed'):
            pair_buckets = [i for i in pair_buckets if int(targets[i]) in labels_available]
        stage_indices.append(pair_buckets)
    manifest_dir = run_dir / 'manifests'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_dir / 'assigned_images_by_destination.json', 'w', encoding='utf-8') as mf:
        json.dump({str(c): {'indices': buckets[c], 'true_label_counts':
                            {str(k): int(sum(targets[i] == k for i in buckets[c])) for k in range(10)}}
                   for c in range(10)}, mf, ensure_ascii=False)

    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg['learning_rate']),
                                 weight_decay=float(cfg['weight_decay']))
    start_stage, start_epoch = 0, 0
    replay_memory, ewc_state = [], None
    stage_acc, records, histories, step_histories = [], [], [], []
    best_val_by_stage = {}
    accumulated_elapsed = 0.0
    epoch_started_at = time.time()

    if checkpoint_path.exists() and not cfg.get('overwrite', False):
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start_stage, start_epoch = int(state['next_stage']), int(state['next_epoch'])
        replay_memory = state['replay_memory']
        ewc_state = state['ewc_state']
        stage_acc, records, histories = state['stage_acc'], state['records'], state['histories']
        step_histories = state.get('step_histories', [])
        best_val_by_stage = state.get('best_val_by_stage', {})
        accumulated_elapsed = float(state.get('accumulated_elapsed', 0.0))
        restore_rng(state['rng'])
        print(f'[RESUME] {key}: stage={start_stage+1}, epoch={start_epoch+1}', flush=True)

    # Последовательно обучаем модель на пяти этапах, каждый из которых добавляет два класса.
    for stage in range(start_stage, 5):
        new_nominal = order[2*stage:2*stage+2]
        stage_ids = stage_indices[stage]
        # Выбираем данные для текущего метода: все накопленные данные, Replay-выборка или только текущий этап.
        if method == 'joint':
            current_ids = [i for s in range(stage + 1) for i in stage_indices[s]]
        elif method.startswith('replay'):
            current_ids = balanced_replay_ids(stage_ids, replay_memory, int(seed) + stage * 10007 + 73)
        else:
            current_ids = list(stage_ids)
        train_ds = CIFARSubset(train, current_ids)
        stage_labels = list(order[:2*stage+2])
        steps_per_epoch = max(1, int(np.ceil(len(current_ids) / batch_size)))
        epoch0 = start_epoch if stage == start_stage else 0

        for epoch in range(epoch0, epochs):
            epoch_t0 = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            loss, updates, train_acc, batch_records = train_epoch(
                model, train_ds, optimizer, device, stage_labels, batch_size, workers,
                ewc_state=ewc_state, ewc_lambda=get_ewc_lambda(method),
                max_steps=steps_per_epoch
            )
            # Валидация проводится по всем классам, уже встречавшимся к этому этапу.
            val_ids_stage = [int(i) for i in val_ids if targets[i] in set(stage_labels)]
            val_acc, val_per_class = evaluate(model, train, val_ids_stage, stage_labels,
                                  batch_size, workers, device)
            for br in batch_records:
                step_histories.append({'experiment': experiment, 'seed': int(seed),
                    'order': order_name, 'method': method, 'stage': stage + 1,
                    'epoch': epoch + 1, **br})
            histories.append({
                'experiment': experiment, 'seed': int(seed), 'order': order_name,
                'method': method, 'stage': stage + 1, 'epoch': epoch + 1,
                'train_loss': loss, 'train_accuracy': train_acc, 'val_accuracy': val_acc,
                'val_per_class_json': json.dumps(val_per_class, ensure_ascii=False),
                'learning_rate': optimizer.param_groups[0]['lr'],
                'optimizer_updates': updates, 'epoch_seconds': time.time() - epoch_t0,
                'gpu_peak_memory_bytes': int(torch.cuda.max_memory_allocated(device)) if torch.cuda.is_available() else 0,
                'train_examples_in_stage': len(stage_ids),
                'active_true_labels': ' '.join(map(str, stage_labels)),
            })
            # Дополнительная диагностика на тестовой выборке после каждой эпохи.
            if cfg.get('evaluate_test_each_epoch', True):
                epoch_test_ids = [i for i, y in enumerate(test.targets) if int(y) in set(stage_labels)]
                epoch_test_acc, epoch_test_pc = evaluate(
                    model, test, epoch_test_ids, stage_labels, batch_size, workers, device,
                    output_dir=run_dir / 'epoch_metrics',
                    tag=f'stage{stage+1}_epoch{epoch+1}_test')
                histories[-1]['test_accuracy_diagnostic_only'] = epoch_test_acc
                histories[-1]['test_per_class_json'] = json.dumps(epoch_test_pc, ensure_ascii=False)

            if cfg.get('save_every_epoch_weights', True):
                epoch_weights_dir = run_dir / 'epoch_weights' / f'stage_{stage+1:02d}'
                epoch_weights_dir.mkdir(parents=True, exist_ok=True)
                atomic_torch_save({
                    'model': model.state_dict(), 'experiment': experiment,
                    'seed': int(seed), 'order': order_name, 'method': method,
                    'stage': stage + 1, 'epoch': epoch + 1,
                    'train_loss': loss, 'train_accuracy': train_acc,
                    'val_accuracy': val_acc,
                    'active_true_labels': stage_labels,
                }, epoch_weights_dir / f'epoch_{epoch+1:03d}.pt')

            stage_best = float(best_val_by_stage.get(str(stage + 1), -1.0))
            if val_acc > stage_best:
                best_val_by_stage[str(stage + 1)] = val_acc
                atomic_torch_save({
                    'model': model.state_dict(), 'experiment': experiment,
                    'seed': int(seed), 'order': order_name, 'method': method,
                    'stage': stage + 1, 'epoch': epoch + 1, 'val_accuracy': val_acc,
                    'active_true_labels': stage_labels,
                }, run_dir / f'best_validation_stage_{stage+1}.pt')

            is_last_epoch = (epoch + 1 == epochs)
            if is_last_epoch:
                if method.startswith('ewc'):
                    stage_ds = CIFARSubset(train, stage_ids)
                    fresh = fisher_diag(model, stage_ds, device, batch_size, workers,
                                        stage_labels, int(cfg['fisher_batches']))
                    if ewc_state is None:
                        ewc_state = [(p.detach().clone(), f)
                                     for p, f in zip(model.parameters(), fresh)]
                    else:
                        ewc_state = [(p.detach().clone(), old_f + new_f)
                                     for p, (_, old_f), new_f
                                     in zip(model.parameters(), ewc_state, fresh)]
                    fisher_dir = run_dir / 'ewc_state'
                    fisher_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(fisher_dir / f'fisher_after_stage_{stage+1}.npz',
                        **{f'fisher_{i}': f.detach().cpu().numpy() for i, (_, f) in enumerate(ewc_state)},
                        **{f'reference_{i}': ref.detach().cpu().numpy() for i, (ref, _) in enumerate(ewc_state)})
                if method.startswith('replay'):
                    budget = int(method.replace('replay', ''))
                    labels_seen = list(stage_labels)
                    prior_labels = set() if stage == 0 else set(sorted({int(targets[i]) for s in range(stage) for i in stage_indices[s]}))
                    new_labels = set(stage_labels) - prior_labels
                    per_class = budget // max(len(labels_seen), 1)
                    remainder = budget % max(len(labels_seen), 1)
                    new_memory = []
                    rng = np.random.default_rng(int(seed) + stage * 1009 + 31)
                    for j, cls in enumerate(labels_seen):
                        source_ids = list(stage_ids) + list(replay_memory)
                        candidates = np.asarray([i for i in source_ids if int(targets[i]) == int(cls)], dtype=np.int64)
                        rng.shuffle(candidates)
                        take = per_class + (1 if j < remainder else 0)
                        new_memory.extend(candidates[:take].tolist())
                    replay_memory = new_memory
                    replay_dir = run_dir / 'replay_memory'
                    replay_dir.mkdir(parents=True, exist_ok=True)
                    np.save(replay_dir / f'indices_after_stage_{stage+1}.npy',
                            np.asarray(replay_memory, dtype=np.int32))
                    with open(replay_dir / f'labels_after_stage_{stage+1}.json', 'w', encoding='utf-8') as rf:
                        json.dump({str(c): int(sum(targets[i] == c for i in replay_memory)) for c in range(10)}, rf, indent=2)

                test_ids = [i for i, y in enumerate(test.targets) if int(y) in set(stage_labels)]
                test_acc, per_class = evaluate(
                    model, test, test_ids, stage_labels, batch_size, workers, device,
                    output_dir=run_dir / 'stage_metrics', tag=f'stage{stage+1}_test'
                )
                pair_acc = pair_accuracy_from_classes(per_class, order, stage + 1)
                val_stage_acc, _ = evaluate(model, train, val_ids_stage, stage_labels,
                                            batch_size, workers, device)
                stage_acc.append(test_acc)
                elapsed = accumulated_elapsed + (time.time() - epoch_started_at)
                records.append({
                    'experiment': experiment, 'seed': int(seed), 'order': order_name,
                    'method': method, 'stage': stage + 1,
                    'nominal_new_classes': ' '.join(map(str, new_nominal)),
                    'active_true_labels': ' '.join(map(str, stage_labels)),
                    'test_accuracy': test_acc, 'val_accuracy': val_stage_acc,
                    'elapsed_seconds': elapsed, 'replay_memory_examples': len(replay_memory),
                    'stage_train_examples': len(stage_ids), 'optimizer_updates_per_epoch': updates,
                    'per_class_accuracy_json': json.dumps(per_class, ensure_ascii=False),
                'per_class_metrics_json': json.dumps(per_class, ensure_ascii=False),
                    'pair_accuracy_json': json.dumps(pair_accuracy_from_classes(per_class, order, stage + 1), ensure_ascii=False),
                })
                atomic_torch_save({
                    'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'seed': int(seed), 'order': order_name, 'method': method,
                    'experiment': experiment, 'stage': stage + 1,
                    'stage_accuracies': stage_acc, 'active_true_labels': stage_labels,
                }, run_dir / f'last_stage_{stage+1}.pt')

            # Сохраняем точку продолжения, чтобы обучение можно было возобновить после остановки.
            next_stage = stage + 1 if is_last_epoch else stage
            next_epoch = 0 if is_last_epoch else epoch + 1
            elapsed_now = accumulated_elapsed + (time.time() - epoch_started_at)
            state = {
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'next_stage': next_stage, 'next_epoch': next_epoch,
                'replay_memory': replay_memory, 'ewc_state': ewc_state,
                'stage_acc': stage_acc, 'records': records, 'histories': histories,
                'step_histories': step_histories,
                'best_val_by_stage': best_val_by_stage,
                'accumulated_elapsed': elapsed_now, 'rng': capture_rng(),
            }
            atomic_torch_save(state, checkpoint_path)
            atomic_csv(histories, run_dir / 'training_history.csv')
            atomic_csv(step_histories, run_dir / 'batch_history.csv')
            atomic_csv(records, run_dir / 'stage_metrics.csv')
            print(f'[{experiment}] {key} | stage {stage+1}/5 | epoch {epoch+1}/{epochs} '
                  f'| loss={loss:.4f} | val={val_acc:.4f}', flush=True)

        start_epoch = 0
        accumulated_elapsed += time.time() - epoch_started_at
        epoch_started_at = time.time()
        aggregate_outputs(output_root)

    atomic_torch_save({
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'seed': int(seed), 'order': order_name, 'method': method,
        'experiment': experiment, 'stage': 5, 'stage_accuracies': stage_acc,
        'completed': True, 'rng': capture_rng(),
        'replay_memory': replay_memory, 'ewc_state': ewc_state,
        'training_history': histories, 'batch_history': step_histories,
        'stage_metrics': records, 'best_val_by_stage': best_val_by_stage,
        'config': cfg,
    }, run_dir / 'final_model.pt')
    try:
        checkpoint_path.unlink()
    except FileNotFoundError:
        pass
    atomic_csv(histories, run_dir / 'training_history.csv')
    atomic_csv(step_histories, run_dir / 'batch_history.csv')
    atomic_csv(records, run_dir / 'stage_metrics.csv')
    return records, histories


# Собираем результаты отдельных запусков в общие таблицы и строим графики точности.
def aggregate_outputs(output_root):
    root = Path(output_root)
    run_records, run_histories, run_steps = [], [], []
    for p in (root / 'runs').glob('*/stage_metrics.csv'):
        try: run_records.extend(pd.read_csv(p).to_dict('records'))
        except Exception: pass
    for p in (root / 'runs').glob('*/training_history.csv'):
        try: run_histories.extend(pd.read_csv(p).to_dict('records'))
        except Exception: pass
    for p in (root / 'runs').glob('*/batch_history.csv'):
        try: run_steps.extend(pd.read_csv(p).to_dict('records'))
        except Exception: pass
    if run_records:
        df = pd.DataFrame(run_records)
        atomic_csv(df.to_dict('records'), root / 'metrics_all.csv')
        atomic_csv(df.to_dict('records'), root / 'metrics.csv')
        summary = (df.groupby(['experiment', 'method', 'stage'])['test_accuracy']
                     .agg(['mean', 'std', 'min', 'max', 'count']).reset_index())
        atomic_csv(summary.to_dict('records'), root / 'summary_by_stage.csv')
        final = df[df['stage'] == 5]
        final_summary = (final.groupby(['experiment', 'method'])['test_accuracy']
                         .agg(['mean', 'std', 'min', 'max', 'count']).reset_index())
        atomic_csv(final_summary.to_dict('records'), root / 'final_comparison.csv')
        for exp, group in df.groupby('experiment'):
            plt.figure(figsize=(10, 6))
            for method, mg in group.groupby('method'):
                s = mg.groupby('stage')['test_accuracy'].mean().sort_index()
                plt.plot(s.index, s.values, marker='o', label=method)
            plt.xlabel('Этап обучения'); plt.ylabel('Test accuracy')
            plt.title(f'Точность по этапам — {exp}'); plt.xticks([1,2,3,4,5])
            plt.grid(True, alpha=.3); plt.legend(fontsize=8); plt.tight_layout()
            plt.savefig(root / f'accuracy_curves_{exp}.png', dpi=180); plt.close()
    if run_histories:
        atomic_csv(run_histories, root / 'training_history_all.csv')
    if run_steps:
        atomic_csv(run_steps, root / 'batch_history_all.csv')


# Точка входа: читаем конфигурацию, загружаем данные и запускаем все комбинации экспериментов.
def main():
    parser = argparse.ArgumentParser(description='Обучение и оценка моделей на CIFAR-10')
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument('--config', default=str(project_root / 'configs' / 'full.json'),
                        help='Путь к JSON-конфигурации (по умолчанию configs/full.json)')
    args = parser.parse_args()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (project_root / config_path).resolve()
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    output_root = Path(cfg['output_dir']).expanduser()
    if not output_root.is_absolute():
        output_root = project_root / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    data_root = Path(cfg['data_dir']).expanduser()
    if not data_root.is_absolute():
        data_root = project_root / data_root
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)

    train, test, targets, train_ids, val_ids = load_data(
        data_root, cfg['validation_fraction'], cfg['split_seed'])
    orders = cfg['orders']
    # По запросу запускаем оба сценария независимо от старого списка в JSON:
    # clean сохраняет изображения в исходных классах, mixed перемешивает их между корзинами.
    experiments = ['clean', 'mixed']
    all_methods = cfg.get('methods', METHODS_DEFAULT)

    split_dir = output_root / 'splits'
    split_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(split_dir / 'cifar10_split_indices.npz',
                        train_ids=train_ids, val_ids=val_ids,
                        test_ids=np.arange(len(test.targets)))
    with open(output_root / 'config_used.json', 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    with open(output_root / 'run_environment.json', 'w', encoding='utf-8') as f:
        json.dump({
            'torch': torch.__version__, 'numpy': np.__version__,
            'cuda_available': torch.cuda.is_available(),
            'device': str(device),
            'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
            'python': os.sys.version,
        }, f, ensure_ascii=False, indent=2)

    # Перебираем эксперименты, случайные seed, порядки предъявления классов и методы.
    for experiment in experiments:
        for seed in cfg['seeds']:
            for order_name, order in orders.items():
                for method in all_methods:
                    key = run_key(experiment, seed, order_name, method)
                    final_path = output_root / 'runs' / key / 'final_model.pt'
                    if final_path.exists() and not cfg.get('overwrite', False):
                        print(f'skip {key}', flush=True)
                        continue
                    try:
                        run_one(cfg, experiment, seed, order_name, order, method,
                                train, test, targets, train_ids, val_ids,
                                output_root, device)
                    except Exception:
                        err_dir = output_root / 'errors'
                        err_dir.mkdir(parents=True, exist_ok=True)
                        with open(err_dir / f'{key}.txt', 'w', encoding='utf-8') as f:
                            f.write(traceback.format_exc())
                        raise
                    aggregate_outputs(output_root)
    aggregate_outputs(output_root)
    print(f'{output_root.resolve()}', flush=True)


if __name__ == '__main__':
    main()
