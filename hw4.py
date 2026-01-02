# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 21:46:59 2026

@author: Eddy
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 20:04:28 2026

@author: Eddy
"""

import pandas as pd
import numpy as np
from itertools import combinations
import time
from collections import defaultdict
import json
import warnings
import os
warnings.filterwarnings('ignore')


class AssociationRuleMiner:
    def __init__(self):
        self.transactions = []
        self.items = set()
        self.item_counts = defaultdict(int)
        self.item_names = {}
        self.item_id_to_name = {}
        self.name_to_item_id = {}

    def load_data(self, file_path='交易資料集(2).xlsx'):
        """載入交易資料集"""
        print(f"正在載入資料檔案: {file_path}")

        if not os.path.exists(file_path):
            print(f"錯誤: 檔案 {file_path} 不存在")
            print("請確保 '交易資料集(2).xlsx' 檔案在當前目錄中")
            return None

        try:
            df = pd.read_excel(file_path)
        except Exception as e:
            print(f"讀取Excel檔案時發生錯誤: {e}")
            print("請確認檔案格式是否正確")
            return None

        print(f"原始資料: {len(df)} 筆記錄")

        # 需求1: 剔除數量為零或負值的交易
        original_count = len(df)
        df = df[df['QUANTITY'] > 0]
        removed_count = original_count - len(df)
        print(f"已剔除 {removed_count} 筆退貨/註銷交易 (QUANTITY ≤ 0)")

        # 建立商品名稱映射
        for _, row in df.iterrows():
            item_id = str(row['ITEM_ID'])
            item_no = str(row['ITEM_NO']) if pd.notna(
                row['ITEM_NO']) else f"商品_{item_id}"

            self.item_names[item_id] = item_no
            self.item_id_to_name[item_id] = item_no

            if item_no not in self.name_to_item_id:
                self.name_to_item_id[item_no] = []
            self.name_to_item_id[item_no].append(item_id)

        # 建立交易記錄
        transactions_dict = {}
        for _, row in df.iterrows():
            invoice_no = str(row['INVOICE_NO']).strip()
            item_id = str(row['ITEM_ID'])

            if not invoice_no or invoice_no == 'nan':
                continue

            if invoice_no not in transactions_dict:
                transactions_dict[invoice_no] = set()

            transactions_dict[invoice_no].add(item_id)
            self.items.add(item_id)
            self.item_counts[item_id] += 1

        self.transactions = list(transactions_dict.values())
        print(f"載入完成！")
        print(f"• 有效交易: {len(self.transactions)} 筆")
        print(f"• 不同商品: {len(self.items)} 個")
        print(f"• 商品名稱對應: {len(self.item_id_to_name)} 筆")

        return df

    def _apriori_gen(self, Lk_minus_1):
        """產生候選項集"""
        candidates = set()

        for i in range(len(Lk_minus_1)):
            for j in range(i+1, len(Lk_minus_1)):
                itemset1 = list(Lk_minus_1[i])
                itemset2 = list(Lk_minus_1[j])

                itemset1.sort()
                itemset2.sort()

                if itemset1[:-1] == itemset2[:-1]:
                    new_itemset = frozenset(set(itemset1) | set(itemset2))
                    candidates.add(new_itemset)

        pruned_candidates = set()
        for candidate in candidates:
            is_valid = True
            subsets = combinations(candidate, len(candidate)-1)

            for subset in subsets:
                if frozenset(subset) not in Lk_minus_1:
                    is_valid = False
                    break

            if is_valid:
                pruned_candidates.add(candidate)

        return list(pruned_candidates)

    def _generate_rules(self, frequent_itemsets, min_confidence, total_transactions):
        """從頻繁項集產生關聯規則"""
        rules = []
        itemset_support = {}

        # 計算每個項集的支持度
        for k_itemsets in frequent_itemsets:
            for itemset in k_itemsets:
                count = 0
                for transaction in self.transactions:
                    if itemset.issubset(transaction):
                        count += 1

                support = count / total_transactions
                itemset_support[itemset] = support

        # 產生規則
        for k_itemsets in frequent_itemsets:
            for itemset in k_itemsets:
                if len(itemset) < 2:
                    continue

                itemset_list = list(itemset)
                for i in range(1, len(itemset_list)):
                    for antecedent in combinations(itemset_list, i):
                        antecedent_set = frozenset(antecedent)
                        consequent_set = itemset - antecedent_set

                        if not consequent_set:
                            continue

                        if antecedent_set in itemset_support and itemset_support[antecedent_set] > 0:
                            confidence = itemset_support[itemset] / \
                                itemset_support[antecedent_set]
                        else:
                            confidence = 0

                        if confidence >= min_confidence:
                            consequent_support = itemset_support[
                                consequent_set] if consequent_set in itemset_support else 0
                            lift = confidence / consequent_support if consequent_support > 0 else 0

                            rules.append({
                                'antecedent': antecedent_set,
                                'consequent': consequent_set,
                                'support': itemset_support[itemset],
                                'confidence': confidence,
                                'lift': lift
                            })

        # 需求2: 移除冗餘規則
        rules = self._remove_redundant_rules(rules)
        return rules

    def apriori(self, min_support, min_confidence):
        """Apriori演算法"""
        print(
            f"\n開始Apriori演算法 (min_support={min_support}, min_confidence={min_confidence})")
        start_time = time.time()
        total_transactions = len(self.transactions)

        if total_transactions == 0:
            print("錯誤: 沒有交易資料")
            return [], 0, []

        # 找出頻繁1項集
        frequent_itemsets = []
        L1 = []
        for item in self.items:
            support = self.item_counts[item] / total_transactions
            if support >= min_support:
                L1.append(frozenset([item]))
        frequent_itemsets.append(L1)

        # 找出頻繁k項集
        k = 2
        while True:
            if len(frequent_itemsets[k-2]) < 2:
                break

            Ck = self._apriori_gen(frequent_itemsets[k-2])
            if not Ck:
                break

            Lk = []
            item_counts = defaultdict(int)
            for transaction in self.transactions:
                trans_set = set(transaction)
                for candidate in Ck:
                    if candidate.issubset(trans_set):
                        item_counts[candidate] += 1

            for itemset in Ck:
                support = item_counts[itemset] / total_transactions
                if support >= min_support:
                    Lk.append(itemset)

            if not Lk:
                break

            frequent_itemsets.append(Lk)
            k += 1

        # 產生關聯規則
        rules = self._generate_rules(
            frequent_itemsets, min_confidence, total_transactions)

        end_time = time.time()
        execution_time = end_time - start_time

        print(f"Apriori完成！找到 {len(rules)} 條關聯規則，執行時間: {execution_time:.2f} 秒")

        return rules, execution_time, frequent_itemsets

    def fp_growth(self, min_support, min_confidence):
        """FP-Growth演算法"""
        print(
            f"\n開始FP-Growth演算法 (min_support={min_support}, min_confidence={min_confidence})")
        start_time = time.time()
        total_transactions = len(self.transactions)

        if total_transactions == 0:
            print("錯誤: 沒有交易資料")
            return [], 0, []

        # FP-Tree節點類別
        class FPNode:
            def __init__(self, item, count, parent):
                self.item = item
                self.count = count
                self.parent = parent
                self.children = {}
                self.next = None

        # 計算項目頻率
        item_counts = defaultdict(int)
        for transaction in self.transactions:
            for item in transaction:
                item_counts[item] += 1

        # 建立頭部表格（只包含頻繁項目）
        header_table = {}
        for item, count in item_counts.items():
            support = count / total_transactions
            if support >= min_support:
                header_table[item] = [count, None]

        # 建立FP-Tree
        root = FPNode(None, 1, None)
        for transaction in self.transactions:
            filtered_items = [
                item for item in transaction if item in header_table]
            if not filtered_items:
                continue

            filtered_items.sort(key=lambda x: header_table[x][0], reverse=True)

            current_node = root
            for item in filtered_items:
                if item in current_node.children:
                    current_node.children[item].count += 1
                else:
                    new_node = FPNode(item, 1, current_node)
                    current_node.children[item] = new_node

                    if header_table[item][1] is None:
                        header_table[item][1] = new_node
                    else:
                        node = header_table[item][1]
                        while node.next is not None:
                            node = node.next
                        node.next = new_node

                current_node = current_node.children[item]

        # 探勘頻繁項集
        def mine_fp(base_pattern, header_table, min_support):
            patterns = []
            items = [item[0] for item in sorted(
                header_table.items(), key=lambda x: x[1][0])]

            for item in items:
                new_pattern = base_pattern.copy()
                new_pattern.add(item)

                # 計算支持度
                node = header_table[item][1]
                count = 0
                while node is not None:
                    count += node.count
                    node = node.next

                support = count / total_transactions
                if support >= min_support:
                    patterns.append((frozenset(new_pattern), support))

                # 建立條件模式基
                conditional_patterns = []
                node = header_table[item][1]

                while node is not None:
                    prefix_path = []
                    parent = node.parent

                    while parent.item is not None:
                        prefix_path.append(parent.item)
                        parent = parent.parent

                    if prefix_path:
                        conditional_patterns.append((prefix_path, node.count))

                    node = node.next

                # 建立條件FP-Tree
                conditional_header_table = defaultdict(lambda: [0, None])

                for pattern, count in conditional_patterns:
                    for p_item in pattern:
                        conditional_header_table[p_item][0] += count

                conditional_header_table = {k: v for k, v in conditional_header_table.items()
                                            if v[0]/total_transactions >= min_support}

                if conditional_header_table:
                    sub_patterns = mine_fp(
                        new_pattern, conditional_header_table, min_support)
                    patterns.extend(sub_patterns)

            return patterns

        # 開始探勘
        all_patterns = mine_fp(set(), header_table, min_support)

        # 整理頻繁項集
        frequent_itemsets_dict = {}
        for pattern, support in all_patterns:
            frequent_itemsets_dict[pattern] = support

        # 產生關聯規則
        rules = []
        for itemset in frequent_itemsets_dict.keys():
            if len(itemset) >= 2:
                itemset_list = list(itemset)
                for i in range(1, len(itemset_list)):
                    for antecedent in combinations(itemset_list, i):
                        antecedent_set = frozenset(antecedent)
                        consequent_set = itemset - antecedent_set

                        if not consequent_set:
                            continue

                        # 計算前提項集的支持度
                        antecedent_count = 0
                        for transaction in self.transactions:
                            if antecedent_set.issubset(transaction):
                                antecedent_count += 1

                        antecedent_support = antecedent_count / total_transactions

                        if antecedent_support > 0:
                            confidence = frequent_itemsets_dict[itemset] / \
                                antecedent_support

                            if confidence >= min_confidence:
                                # 計算結果項集的支持度
                                consequent_count = 0
                                for transaction in self.transactions:
                                    if consequent_set.issubset(transaction):
                                        consequent_count += 1

                                consequent_support = consequent_count / total_transactions
                                lift = confidence / consequent_support if consequent_support > 0 else 0

                                rules.append({
                                    'antecedent': antecedent_set,
                                    'consequent': consequent_set,
                                    'support': frequent_itemsets_dict[itemset],
                                    'confidence': confidence,
                                    'lift': lift
                                })

        # 移除冗餘規則
        rules = self._remove_redundant_rules(rules)

        end_time = time.time()
        execution_time = end_time - start_time

        print(
            f"FP-Growth完成！找到 {len(rules)} 條關聯規則，執行時間: {execution_time:.2f} 秒")

        # 整理頻繁項集格式
        frequent_itemsets = []
        max_len = max(len(itemset) for itemset in frequent_itemsets_dict.keys(
        )) if frequent_itemsets_dict else 0

        for i in range(max_len + 1):
            frequent_itemsets.append([])

        for itemset in frequent_itemsets_dict.keys():
            if len(itemset) > 0:
                frequent_itemsets[len(itemset)-1].append(itemset)

        return rules, execution_time, frequent_itemsets

    def _remove_redundant_rules(self, rules):
        """需求2: 移除冗餘規則"""
        if not rules:
            return rules

        sorted_rules = sorted(rules, key=lambda x: (
            len(x['antecedent']), -x['confidence']))

        non_redundant = []

        for i, rule in enumerate(sorted_rules):
            is_redundant = False

            for j, other_rule in enumerate(sorted_rules):
                if i == j:
                    continue

                # 檢查是否為冗餘規則: X' ⊂ X 且 conf(X'→Y) ≥ conf(X→Y)
                if (other_rule['antecedent'].issubset(rule['antecedent']) and
                    other_rule['consequent'] == rule['consequent'] and
                        other_rule['confidence'] >= rule['confidence']):
                    is_redundant = True
                    break

            if not is_redundant:
                non_redundant.append(rule)

        return non_redundant

    def save_rules(self, rules, filename):
        """需求3: 儲存關聯規則到檔案"""
        serializable_rules = []
        for rule in rules:
            serializable_rules.append({
                'antecedent': list(rule['antecedent']),
                'consequent': list(rule['consequent']),
                'support': rule['support'],
                'confidence': rule['confidence'],
                'lift': rule['lift']
            })

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(serializable_rules, f, indent=2)

        print(f"規則已儲存到 {filename}，共 {len(rules)} 條規則")

    def load_rules(self, filename):
        """需求3: 從檔案載入關聯規則"""
        with open(filename, 'r', encoding='utf-8') as f:
            serializable_rules = json.load(f)

        rules = []
        for rule in serializable_rules:
            rules.append({
                'antecedent': frozenset(rule['antecedent']),
                'consequent': frozenset(rule['consequent']),
                'support': rule['support'],
                'confidence': rule['confidence'],
                'lift': rule['lift']
            })

        print(f"從 {filename} 載入了 {len(rules)} 條規則")
        return rules

    def search_items(self, keyword):
        """搜尋商品"""
        results = []
        keyword_lower = keyword.lower()

        for item_id, name in self.item_id_to_name.items():
            if keyword_lower in name.lower() or keyword_lower in item_id.lower():
                results.append({
                    'item_id': item_id,
                    'name': name,
                    'count': self.item_counts.get(item_id, 0)
                })

        results.sort(key=lambda x: x['count'], reverse=True)
        return results[:20]

    # ============ 新增功能：演算法比較 ============
    def compare_algorithms(self, min_support, min_confidence):
        """比較兩種演算法的執行時間和規則數量"""
        print(
            f"\n演算法比較 (min_support={min_support}, min_confidence={min_confidence})")
        print("=" * 60)

        # Apriori
        print("\n1. 執行Apriori演算法...")
        start_time = time.time()
        apriori_rules, apriori_exec_time, _ = self.apriori(
            min_support, min_confidence)
        apriori_time = time.time() - start_time

        # FP-Growth
        print("\n2. 執行FP-Growth演算法...")
        start_time = time.time()
        fp_rules, fp_exec_time, _ = self.fp_growth(min_support, min_confidence)
        fp_time = time.time() - start_time

        # 建立比較表格
        print("\n" + "=" * 60)
        print("演算法效能比較表格")
        print("=" * 60)
        print(f"{'項目':<20} {'Apriori':<15} {'FP-Growth':<15} {'差異':<15}")
        print("-" * 65)
        print(
            f"{'執行時間(秒)':<20} {apriori_time:<15.4f} {fp_time:<15.4f} {apriori_time-fp_time:<15.4f}")
        print(f"{'規則數量':<20} {len(apriori_rules):<15} {len(fp_rules):<15} {len(apriori_rules)-len(fp_rules):<15}")

        # 計算加速比和效率
        if fp_time > 0:
            speedup = apriori_time / fp_time
            efficiency = (len(fp_rules) / fp_time) / (len(apriori_rules) /
                                                      apriori_time) if apriori_time > 0 and len(apriori_rules) > 0 else 0

            print(f"{'加速比(倍)':<20} {'-':<15} {'-':<15} {speedup:<15.2f}")
            if apriori_time > 0:
                print(
                    f"{'規則/秒':<20} {len(apriori_rules)/apriori_time:<15.2f} {len(fp_rules)/fp_time:<15.2f} {efficiency:<15.2f}")

        # 顯示前3條最佳規則對比
        print("\n" + "=" * 60)
        print("規則品質比較 (前3條最高信心度規則)")
        print("=" * 60)

        if apriori_rules:
            sorted_apriori = sorted(
                apriori_rules, key=lambda x: x['confidence'], reverse=True)[:3]
            sorted_fp = sorted(
                fp_rules, key=lambda x: x['confidence'], reverse=True)[:3]

            print(f"\n{'排名':<5} {'演算法':<10} {'規則':<30} {'信心度':<10} {'支持度':<10}")
            print("-" * 75)

            for i in range(3):
                if i < len(sorted_apriori):
                    rule = sorted_apriori[i]
                    ant_names = [self.item_id_to_name.get(
                        item, item) for item in rule['antecedent']]
                    cons_names = [self.item_id_to_name.get(
                        item, item) for item in rule['consequent']]
                    rule_str = f"{ant_names} → {cons_names}"
                    print(
                        f"{i+1:<5} {'Apriori':<10} {rule_str[:28]:<30} {rule['confidence']:<10.3f} {rule['support']:<10.4f}")

                if i < len(sorted_fp):
                    rule = sorted_fp[i]
                    ant_names = [self.item_id_to_name.get(
                        item, item) for item in rule['antecedent']]
                    cons_names = [self.item_id_to_name.get(
                        item, item) for item in rule['consequent']]
                    rule_str = f"{ant_names} → {cons_names}"
                    print(
                        f"{i+1:<5} {'FP-Growth':<10} {rule_str[:28]:<30} {rule['confidence']:<10.3f} {rule['support']:<10.4f}")

        return apriori_rules, fp_rules, apriori_time, fp_time

    # ============ 新增功能：系統化參數分析 ============
    def analyze_parameter_impact(self, save_to_csv=True):
        """系統化分析參數對規則數量和執行時間的影響"""
        print("\n" + "=" * 80)
        print("系統化參數影響分析")
        print("=" * 80)

        # 定義測試參數範圍
        support_range = [0.01, 0.02, 0.03, 0.04, 0.05]
        confidence_range = [0.3, 0.4, 0.5, 0.6, 0.7]

        print(f"\n測試參數範圍:")
        print(f"• 支持度範圍: {support_range}")
        print(f"• 信心度範圍: {confidence_range}")
        print(f"• 總測試組合: {len(support_range) * len(confidence_range)}")

        results = []
        total_tests = len(support_range) * len(confidence_range)
        current_test = 0

        print(f"\n開始分析...")

        for min_support in support_range:
            for min_confidence in confidence_range:
                current_test += 1
                print(
                    f"\n測試 {current_test}/{total_tests}: support={min_support:.3f}, confidence={min_confidence:.2f}")

                # 使用FP-Growth進行測試（因為較快）
                start_time = time.time()
                rules, exec_time, _ = self.fp_growth(
                    min_support, min_confidence)
                total_time = time.time() - start_time

                # 計算推薦數量（使用前5個熱門商品進行測試）
                if rules and self.items:
                    # 取前5個最常出現的商品進行測試
                    top_items = sorted(self.item_counts.items(
                    ), key=lambda x: x[1], reverse=True)[:5]
                    test_items = [item_id for item_id,
                                  _ in top_items[:2]]  # 取前2個測試

                    recommendations = self.recommend_products(
                        test_items, rules, top_n=10)
                    rec_count = len(recommendations)
                else:
                    rec_count = 0

                # 計算規則品質指標
                if rules:
                    confidences = [r['confidence'] for r in rules]
                    supports = [r['support'] for r in rules]
                    avg_confidence = np.mean(confidences)
                    avg_support = np.mean(supports)
                    max_confidence = max(confidences)
                    high_conf_rules = sum(
                        1 for c in confidences if c >= 0.8)  # 信心度≥0.8的規則
                else:
                    avg_confidence = 0
                    avg_support = 0
                    max_confidence = 0
                    high_conf_rules = 0

                result = {
                    'min_support': min_support,
                    'min_confidence': min_confidence,
                    'rules_count': len(rules),
                    'execution_time': total_time,
                    'avg_confidence': avg_confidence,
                    'avg_support': avg_support,
                    'max_confidence': max_confidence,
                    'recommendations_count': rec_count,
                    'high_confidence_rules': high_conf_rules,
                    'rules_per_second': len(rules)/total_time if total_time > 0 else 0
                }

                results.append(result)

                print(
                    f"  結果: {len(rules)} 條規則, {total_time:.2f} 秒, {rec_count} 個推薦")

        # 顯示分析結果
        print("\n" + "=" * 80)
        print("參數影響分析結果")
        print("=" * 80)

        if results:
            # 建立DataFrame以便顯示和分析
            results_df = pd.DataFrame(results)

            print(f"\n參數分析表格:")
            print(
                f"{'支持度':<8} {'信心度':<8} {'規則數':<8} {'時間(秒)':<10} {'推薦數':<8} {'平均信心度':<10}")
            print("-" * 65)

            for _, row in results_df.iterrows():
                print(f"{row['min_support']:<8.3f} {row['min_confidence']:<8.2f} "
                      f"{row['rules_count']:<8} {row['execution_time']:<10.2f} "
                      f"{row['recommendations_count']:<8} {row['avg_confidence']:<10.3f}")

            # 分析最佳參數組合
            print("\n" + "=" * 80)
            print("最佳參數組合分析")
            print("=" * 80)

            # 最多規則的參數
            max_rules_idx = results_df['rules_count'].idxmax()
            max_rules_row = results_df.loc[max_rules_idx]
            print(f"最多規則組合:")
            print(
                f"  支持度={max_rules_row['min_support']:.3f}, 信心度={max_rules_row['min_confidence']:.2f}")
            print(
                f"  規則數量={max_rules_row['rules_count']} 條, 執行時間={max_rules_row['execution_time']:.2f} 秒")

            # 最快執行的參數
            min_time_idx = results_df['execution_time'].idxmin()
            min_time_row = results_df.loc[min_time_idx]
            print(f"\n最快執行組合:")
            print(
                f"  支持度={min_time_row['min_support']:.3f}, 信心度={min_time_row['min_confidence']:.2f}")
            print(
                f"  執行時間={min_time_row['execution_time']:.2f} 秒, 規則數量={min_time_row['rules_count']} 條")

            # 最高推薦數量的參數
            max_rec_idx = results_df['recommendations_count'].idxmax()
            max_rec_row = results_df.loc[max_rec_idx]
            print(f"\n最多推薦組合:")
            print(
                f"  支持度={max_rec_row['min_support']:.3f}, 信心度={max_rec_row['min_confidence']:.2f}")
            print(
                f"  推薦數量={max_rec_row['recommendations_count']} 個, 規則數量={max_rec_row['rules_count']} 條")

            # 參數與規則數量的關係分析
            print("\n" + "=" * 80)
            print("參數與規則數量關係分析")
            print("=" * 80)

            # 固定信心度，分析支持度的影響
            fixed_confidence = 0.5
            support_analysis = results_df[results_df['min_confidence']
                                          == fixed_confidence].sort_values('min_support')
            if not support_analysis.empty:
                print(f"\n固定信心度={fixed_confidence}時，支持度對規則數量的影響:")
                for _, row in support_analysis.iterrows():
                    print(
                        f"  支持度={row['min_support']:.3f}: {row['rules_count']} 條規則")

            # 固定支持度，分析信心度的影響
            fixed_support = 0.03
            confidence_analysis = results_df[results_df['min_support'] == fixed_support].sort_values(
                'min_confidence')
            if not confidence_analysis.empty:
                print(f"\n固定支持度={fixed_support}時，信心度對規則數量的影響:")
                for _, row in confidence_analysis.iterrows():
                    print(
                        f"  信心度={row['min_confidence']:.2f}: {row['rules_count']} 條規則")

            # 儲存分析結果
            if save_to_csv:
                results_df.to_csv('parameter_analysis_results.csv',
                                  index=False, encoding='utf-8-sig')
                print(f"\n分析結果已儲存至 parameter_analysis_results.csv")

        return results

    def interactive_recommendation(self, rules):
        """需求6: 互動式商品推薦"""
        print("\n" + "="*60)
        print("商品推薦系統")
        print("="*60)

        while True:
            print("\n請選擇操作：")
            print("1. 搜尋商品")
            print("2. 查看熱門商品")
            print("3. 輸入商品進行推薦")
            print("4. 測試推薦案例")
            print("5. 返回主選單")

            choice = input("請輸入選擇 (1-5): ").strip()

            if choice == "1":
                keyword = input("請輸入商品名稱或ID關鍵字: ").strip()
                if keyword:
                    results = self.search_items(keyword)
                    if results:
                        print(f"\n找到 {len(results)} 個商品:")
                        for i, item in enumerate(results, 1):
                            print(
                                f"{i:2d}. ID: {item['item_id']:10s} - {item['name'][:50]:50s} (出現{item['count']:3d}次)")
                    else:
                        print("未找到相關商品")

            elif choice == "2":
                print("\n熱門商品列表:")
                top_items = sorted(self.item_counts.items(),
                                   key=lambda x: x[1], reverse=True)[:20]
                for i, (item_id, count) in enumerate(top_items, 1):
                    name = self.item_id_to_name.get(item_id, "未知商品")
                    print(
                        f"{i:2d}. ID: {item_id:10s} - {name[:50]:50s} (出現{count:3d}次)")

            elif choice == "3":
                self._input_and_recommend(rules)

            elif choice == "4":
                self._test_recommendation_cases(rules)

            elif choice == "5":
                print("返回主選單...")
                break

            else:
                print("無效選擇，請重新輸入")

    def _test_recommendation_cases(self, rules):
        """測試推薦案例（供報告使用）"""
        print("\n" + "="*60)
        print("推薦案例測試")
        print("="*60)

        # 取得熱門商品作為測試案例
        top_items = sorted(self.item_counts.items(),
                           key=lambda x: x[1], reverse=True)[:10]

        if len(top_items) < 2:
            print("商品數量不足，無法測試")
            return

        # 案例1: 單一商品推薦
        print("\n案例1: 單一商品推薦")
        test_item1 = top_items[0][0]
        item1_name = self.item_id_to_name.get(test_item1, "未知商品")
        print(f"輸入商品: {item1_name} (ID: {test_item1})")

        recommendations = self.recommend_products([test_item1], rules, top_n=5)
        if recommendations:
            print("推薦結果:")
            for i, rec in enumerate(recommendations, 1):
                print(
                    f"{i}. {rec['item_name']} (信心度: {rec['confidence']:.3f})")
        else:
            print("無推薦結果")

        # 案例2: 兩個商品組合推薦
        print("\n案例2: 兩個商品組合推薦")
        test_items2 = [top_items[0][0], top_items[1][0]]
        item_names = [self.item_id_to_name.get(
            item, "未知商品") for item in test_items2]
        print(f"輸入商品: {item_names[0]} 和 {item_names[1]}")

        recommendations = self.recommend_products(test_items2, rules, top_n=5)
        if recommendations:
            print("推薦結果:")
            for i, rec in enumerate(recommendations, 1):
                print(
                    f"{i}. {rec['item_name']} (信心度: {rec['confidence']:.3f})")
        else:
            print("無推薦結果")

        # 案例3: 三個商品組合推薦
        print("\n案例3: 三個商品組合推薦")
        if len(top_items) >= 3:
            test_items3 = [top_items[0][0], top_items[1][0], top_items[2][0]]
            item_names = [self.item_id_to_name.get(
                item, "未知商品") for item in test_items3]
            print(f"輸入商品: {', '.join(item_names)}")

            recommendations = self.recommend_products(
                test_items3, rules, top_n=5)
            if recommendations:
                print("推薦結果:")
                for i, rec in enumerate(recommendations, 1):
                    print(
                        f"{i}. {rec['item_name']} (信心度: {rec['confidence']:.3f})")
            else:
                print("無推薦結果")

        input("\n按Enter鍵繼續...")

    def _input_and_recommend(self, rules):
        """處理商品輸入和推薦"""
        print("\n--- 商品推薦 ---")
        print("請輸入商品ID或名稱")
        print("輸入空行結束輸入，或直接按Enter結束")

        input_items = []
        item_ids = []

        while True:
            user_input = input(
                f"商品 {len(input_items)+1} (直接按Enter結束): ").strip()

            # 如果輸入為空
            if not user_input:
                if len(input_items) > 0:
                    print("結束商品輸入，開始生成推薦...")
                    break
                else:
                    print("尚未輸入任何商品，結束推薦")
                    return  # 直接返回，不再循環

            found_items = []

            # 檢查是否為商品ID
            if user_input in self.item_id_to_name:
                found_items.append({
                    'item_id': user_input,
                    'name': self.item_id_to_name[user_input]
                })
            else:
                # 檢查是否為商品名稱
                for name, ids in self.name_to_item_id.items():
                    if user_input.lower() in name.lower():
                        for item_id in ids:
                            found_items.append({
                                'item_id': item_id,
                                'name': name
                            })

            if not found_items:
                print(f"未找到商品: {user_input}")
                print("請重新輸入，或直接按Enter結束")
                continue

            if len(found_items) == 1:
                item = found_items[0]
                input_items.append(item['name'])
                item_ids.append(item['item_id'])
                print(f"已添加: {item['name']} (ID: {item['item_id']})")
            else:
                print(f"找到多個匹配商品:")
                for i, item in enumerate(found_items[:10], 1):
                    print(f"{i}. {item['name']} (ID: {item['item_id']})")

                try:
                    selection = int(input("請選擇商品編號: ")) - 1
                    if 0 <= selection < len(found_items):
                        item = found_items[selection]
                        input_items.append(item['name'])
                        item_ids.append(item['item_id'])
                        print(f"已添加: {item['name']} (ID: {item['item_id']})")
                    else:
                        print("無效選擇")
                except:
                    print("無效輸入")

        if not item_ids:
            print("未輸入任何有效商品")
            return

        print(f"\n您輸入的商品:")
        for i, (name, item_id) in enumerate(zip(input_items, item_ids), 1):
            print(f"{i}. {name} (ID: {item_id})")

        # 進行推薦
        print("\n正在生成推薦...")
        recommendations = self.recommend_products(item_ids, rules, top_n=10)

        if recommendations:
            print(f"\n為您推薦以下商品:")
            for i, rec in enumerate(recommendations, 1):
                print(f"{i:2d}. {rec['item_name'][:60]:60s}")
                print(f"    商品ID: {rec['item_id']}")
                print(f"    信心度: {rec['confidence']:.3f}")
                print(f"    支持度: {rec['support']:.4f}")
                print(f"    提升度: {rec['lift']:.3f}")
        else:
            print("沒有找到相關的推薦商品")

        continue_rec = input("\n是否繼續推薦其他商品組合？ (y/n): ").strip().lower()
        if continue_rec == 'y':
            self._input_and_recommend(rules)

    def recommend_products(self, input_items, rules, top_n=5):
        """需求6: 根據輸入商品推薦相關商品"""
        input_set = set(str(item) for item in input_items)
        recommendations = {}

        for rule in rules:
            if rule['antecedent'].issubset(input_set):
                for item in rule['consequent']:
                    if item not in input_set:  # 不推薦已經輸入的商品
                        if item not in recommendations:  # 同一次推薦中，相同的產品只能出現一次
                            recommendations[item] = {
                                'confidence': rule['confidence'],
                                'support': rule['support'],
                                'lift': rule['lift'],
                                'name': self.item_id_to_name.get(item, "未知商品")
                            }
                        else:
                            # 如果多個規則推薦同一商品，取最高的信心度
                            if rule['confidence'] > recommendations[item]['confidence']:
                                recommendations[item]['confidence'] = rule['confidence']

        # 按信心度排序
        sorted_recs = sorted(recommendations.items(),
                             key=lambda x: x[1]['confidence'],
                             reverse=True)

        # 只返回前top_n個推薦
        result = []
        for i, (item, metrics) in enumerate(sorted_recs[:top_n]):
            result.append({
                'item_id': item,
                'item_name': metrics['name'],
                'confidence': metrics['confidence'],
                'support': metrics['support'],
                'lift': metrics['lift']
            })

        return result


def main():
    """主程式"""
    print("="*80)
    print("關聯規則探勘與推薦系統")
    print("="*80)
    print("需求檢核:")
    print("  ✓ 1. 剔除退貨/註銷交易 (QUANTITY ≤ 0)")
    print("  ✓ 2. 設定不同支持度/信心度，移除冗餘規則")
    print("  ✓ 3. 規則存檔/讀取功能")
    print("  ✓ 4. 比較Apriori與FP-Growth執行時間")
    print("  ✓ 5. 分析參數對推薦數量的影響")
    print("  ✓ 6. 互動式商品推薦 (相同產品只出現一次)")
    print("="*80)

    # 建立關聯規則探勘器
    miner = AssociationRuleMiner()

    # 自動載入資料
    print("\n自動載入 '交易資料集(2).xlsx'...")
    df = miner.load_data()

    if df is None:
        print("程式結束")
        return

    # 主選單
    while True:
        print("\n" + "="*60)
        print("主選單")
        print("="*60)
        print("1. 探勘關聯規則 (Apriori)")
        print("2. 探勘關聯規則 (FP-Growth)")
        print("3. 演算法比較")
        print("4. 系統化參數分析")
        print("5. 商品推薦系統")
        print("6. 規則管理")
        print("7. 退出")

        choice = input("\n請選擇操作 (1-7): ").strip()

        if choice == "1":
            # 需求4: Apriori演算法
            try:
                print("\n--- 探勘關聯規則 (Apriori) ---")
                min_support = float(input("輸入最小支持度 (0-1, 建議0.01-0.05): "))
                min_confidence = float(input("輸入最小信心度 (0-1, 建議0.3-0.7): "))

                rules, time_taken, _ = miner.apriori(
                    min_support, min_confidence)

                # 顯示前5條規則
                if rules:
                    print(f"\n前5條高信心度規則:")
                    sorted_rules = sorted(
                        rules, key=lambda x: x['confidence'], reverse=True)[:5]
                    for i, rule in enumerate(sorted_rules, 1):
                        ant_names = [miner.item_id_to_name.get(
                            item, item) for item in rule['antecedent']]
                        cons_names = [miner.item_id_to_name.get(
                            item, item) for item in rule['consequent']]
                        print(f"{i}. {ant_names} → {cons_names}")
                        print(
                            f"   支持度: {rule['support']:.4f}, 信心度: {rule['confidence']:.3f}, 提升度: {rule['lift']:.3f}")

                # 需求3: 詢問是否儲存規則
                save = input("\n是否儲存規則？ (y/n): ").strip().lower()
                if save == 'y':
                    filename = input("輸入檔名 (預設: apriori_rules.json): ").strip()
                    if not filename:
                        filename = "apriori_rules.json"
                    miner.save_rules(rules, filename)

            except ValueError:
                print("錯誤: 請輸入有效的數字")
            except Exception as e:
                print(f"錯誤: {e}")

        elif choice == "2":
            # 需求4: FP-Growth演算法
            try:
                print("\n--- 探勘關聯規則 (FP-Growth) ---")
                min_support = float(input("輸入最小支持度 (0-1, 建議0.01-0.05): "))
                min_confidence = float(input("輸入最小信心度 (0-1, 建議0.3-0.7): "))

                rules, time_taken, _ = miner.fp_growth(
                    min_support, min_confidence)

                # 顯示前5條規則
                if rules:
                    print(f"\n前5條高信心度規則:")
                    sorted_rules = sorted(
                        rules, key=lambda x: x['confidence'], reverse=True)[:5]
                    for i, rule in enumerate(sorted_rules, 1):
                        ant_names = [miner.item_id_to_name.get(
                            item, item) for item in rule['antecedent']]
                        cons_names = [miner.item_id_to_name.get(
                            item, item) for item in rule['consequent']]
                        print(f"{i}. {ant_names} → {cons_names}")
                        print(
                            f"   支持度: {rule['support']:.4f}, 信心度: {rule['confidence']:.3f}, 提升度: {rule['lift']:.3f}")

                # 需求3: 詢問是否儲存規則
                save = input("\n是否儲存規則？ (y/n): ").strip().lower()
                if save == 'y':
                    filename = input("輸入檔名 (預設: fp_rules.json): ").strip()
                    if not filename:
                        filename = "fp_rules.json"
                    miner.save_rules(rules, filename)

            except ValueError:
                print("錯誤: 請輸入有效的數字")
            except Exception as e:
                print(f"錯誤: {e}")

        elif choice == "3":
            # 需求4: 演算法比較
            try:
                print("\n--- 演算法比較 (需求4) ---")
                min_support = float(input("輸入最小支持度 (0-1): "))
                min_confidence = float(input("輸入最小信心度 (0-1): "))

                apriori_rules, fp_rules, apriori_time, fp_time = miner.compare_algorithms(
                    min_support, min_confidence)

                # 詢問是否儲存比較結果
                save = input("\n是否儲存比較結果？ (y/n): ").strip().lower()
                if save == 'y':
                    comparison_results = {
                        'parameters': {
                            'min_support': min_support,
                            'min_confidence': min_confidence
                        },
                        'apriori': {
                            'rules_count': len(apriori_rules),
                            'execution_time': apriori_time
                        },
                        'fp_growth': {
                            'rules_count': len(fp_rules),
                            'execution_time': fp_time
                        },
                        'speedup': apriori_time / fp_time if fp_time > 0 else 0
                    }

                    with open('algorithm_comparison.json', 'w', encoding='utf-8') as f:
                        json.dump(comparison_results, f, indent=2)
                    print("比較結果已儲存至 algorithm_comparison.json")

            except ValueError:
                print("錯誤: 請輸入有效的數字")
            except Exception as e:
                print(f"錯誤: {e}")

        elif choice == "4":
            # 需求2,5: 系統化參數分析
            try:
                print("\n--- 系統化參數分析 (需求2,5) ---")
                print("將分析不同參數設定對規則數量和推薦數量的影響")
                print("此分析可能需要一些時間...")

                confirm = input("\n開始分析？ (y/n): ").strip().lower()
                if confirm == 'y':
                    results = miner.analyze_parameter_impact(save_to_csv=True)

                    # 顯示參數分析摘要
                    if results:
                        print("\n" + "="*60)
                        print("分析摘要")
                        print("="*60)

                        # 計算統計資訊
                        total_rules = sum(r['rules_count'] for r in results)
                        avg_time = np.mean([r['execution_time']
                                           for r in results])
                        avg_recs = np.mean(
                            [r['recommendations_count'] for r in results])

                        print(f"總測試組合數: {len(results)}")
                        print(f"總規則數量: {total_rules}")
                        print(f"平均執行時間: {avg_time:.2f} 秒")
                        print(f"平均推薦數量: {avg_recs:.1f}")

                        # 顯示最佳參數組合
                        max_rules = max(
                            results, key=lambda x: x['rules_count'])
                        min_time = min(
                            results, key=lambda x: x['execution_time'])
                        max_recs = max(
                            results, key=lambda x: x['recommendations_count'])

                        print(f"\n最佳參數組合:")
                        print(
                            f"  最多規則: s={max_rules['min_support']:.3f}, c={max_rules['min_confidence']:.2f} ({max_rules['rules_count']} 規則)")
                        print(
                            f"  最快執行: s={min_time['min_support']:.3f}, c={min_time['min_confidence']:.2f} ({min_time['execution_time']:.2f} 秒)")
                        print(
                            f"  最多推薦: s={max_recs['min_support']:.3f}, c={max_recs['min_confidence']:.2f} ({max_recs['recommendations_count']} 推薦)")

            except Exception as e:
                print(f"錯誤: {e}")

        elif choice == "5":
            # 需求6: 商品推薦系統
            try:
                print("\n--- 商品推薦系統 (需求6) ---")
                filename = input(
                    "輸入規則檔名 (預設: association_rules.json): ").strip()
                if not filename:
                    filename = "association_rules.json"

                rules = miner.load_rules(filename)
                miner.interactive_recommendation(rules)

            except FileNotFoundError:
                print(f"錯誤: 找不到檔案 {filename}")
                print("請先探勘規則或確保規則檔案存在")
            except Exception as e:
                print(f"錯誤: {e}")

        elif choice == "6":
            # 需求3: 規則管理
            print("\n--- 規則管理 (需求3) ---")
            print("1. 儲存規則")
            print("2. 載入規則")
            print("3. 檢視規則統計")

            sub_choice = input("請選擇 (1-3): ").strip()

            if sub_choice == "1":
                try:
                    # 需要先有規則才能儲存
                    print("\n請先探勘規則或使用預設參數探勘...")
                    use_fp = input(
                        "使用FP-Growth算法？ (y/n): ").strip().lower() == 'y'

                    min_support = float(
                        input("最小支持度 (預設0.03): ").strip() or "0.03")
                    min_confidence = float(
                        input("最小信心度 (預設0.5): ").strip() or "0.5")

                    if use_fp:
                        rules, _, _ = miner.fp_growth(
                            min_support, min_confidence)
                    else:
                        rules, _, _ = miner.apriori(
                            min_support, min_confidence)

                    filename = input(
                        "儲存檔名 (預設: association_rules.json): ").strip()
                    if not filename:
                        filename = "association_rules.json"

                    miner.save_rules(rules, filename)

                except Exception as e:
                    print(f"錯誤: {e}")

            elif sub_choice == "2":
                filename = input("載入檔名 (預設: association_rules.json): ").strip()
                if not filename:
                    filename = "association_rules.json"

                try:
                    rules = miner.load_rules(filename)
                    if rules:
                        print(f"\n規則統計:")
                        print(f"  總規則數: {len(rules)}")

                        # 計算信心度統計
                        confidences = [r['confidence'] for r in rules]
                        supports = [r['support'] for r in rules]

                        print(f"  平均信心度: {np.mean(confidences):.3f}")
                        print(f"  最高信心度: {max(confidences):.3f}")
                        print(f"  平均支持度: {np.mean(supports):.4f}")

                        # 顯示前3條規則
                        print(f"\n前3條規則:")
                        sorted_rules = sorted(
                            rules, key=lambda x: x['confidence'], reverse=True)[:3]
                        for i, rule in enumerate(sorted_rules, 1):
                            ant_names = [miner.item_id_to_name.get(
                                item, item) for item in rule['antecedent']]
                            cons_names = [miner.item_id_to_name.get(
                                item, item) for item in rule['consequent']]
                            print(f"{i}. {ant_names} → {cons_names}")
                            print(
                                f"   支持度: {rule['support']:.4f}, 信心度: {rule['confidence']:.3f}")

                except FileNotFoundError:
                    print(f"錯誤: 找不到檔案 {filename}")
                except Exception as e:
                    print(f"錯誤: {e}")

            elif sub_choice == "3":
                # 檢視規則統計（需要先載入規則）
                filename = input("規則檔名 (預設: association_rules.json): ").strip()
                if not filename:
                    filename = "association_rules.json"

                try:
                    rules = miner.load_rules(filename)
                    if rules:
                        print(f"\n規則統計分析:")
                        print(f"  總規則數: {len(rules)}")

                        # 分析規則長度分佈
                        rule_lengths = [
                            len(r['antecedent']) + len(r['consequent']) for r in rules]
                        print(f"  平均規則長度: {np.mean(rule_lengths):.1f}")
                        print(f"  最長規則: {max(rule_lengths)} 項")

                        # 分析信心度分佈
                        confidences = [r['confidence'] for r in rules]
                        bins = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
                        for i in range(len(bins)-1):
                            count = sum(
                                1 for c in confidences if bins[i] <= c < bins[i+1])
                            print(
                                f"  信心度 {bins[i]:.1f}-{bins[i+1]:.1f}: {count} 條規則")

                except Exception as e:
                    print(f"錯誤: {e}")

        elif choice == "7":
            print("\n感謝使用，再見！")
            break

        else:
            print("無效選擇，請重新輸入")


if __name__ == "__main__":
    main()
