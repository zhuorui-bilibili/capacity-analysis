import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ================== 配置 ==================
HISTORY_FILE = "work_data_detailed.xlsx"
TODAY_DATA_FILE = "today_data.xlsx"
TOMORROW_PLAN_FILE = "tomorrow_plan.xlsx"
OUTPUT_REPORT = "绩效与产能分析报告.xlsx"
EFFICIENCY_THRESHOLD = 0.9

# 获取程序所在目录（支持打包后的 exe）
if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

HISTORY_FILE = os.path.join(BASE_DIR, HISTORY_FILE)
TODAY_DATA_FILE = os.path.join(BASE_DIR, TODAY_DATA_FILE)
TOMORROW_PLAN_FILE = os.path.join(BASE_DIR, TOMORROW_PLAN_FILE)
OUTPUT_REPORT = os.path.join(BASE_DIR, OUTPUT_REPORT)
# ==========================================

def load_and_clean(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    df = pd.read_excel(filepath)
    duration_col = None
    for col in df.columns:
        if '时长' in col or '分钟' in col or '总时长' in col:
            duration_col = col
            break
    if duration_col is None:
        raise ValueError("未找到总时长列")
    
    emp_col = None
    for col in df.columns:
        if '员工' in col or 'ID' in col:
            emp_col = col
            break
    if emp_col is None:
        raise ValueError("未找到员工ID列")
    
    date_col = None
    for col in df.columns:
        if '日期' in col:
            date_col = col
            break
    
    df[duration_col] = pd.to_numeric(df[duration_col], errors='coerce')
    df = df.dropna(subset=[duration_col])
    
    exclude = [duration_col, emp_col]
    if date_col:
        exclude.append(date_col)
    feature_cols = [c for c in df.columns if c not in exclude]
    
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    return df, duration_col, emp_col, feature_cols, date_col

def get_standard_efficiency(df, duration_col, feature_cols):
    X = df[feature_cols].values
    y = df[duration_col].values
    model = LinearRegression()
    model.fit(X, y)
    std_coef = pd.Series(model.coef_, index=feature_cols)
    intercept = model.intercept_
    r2 = model.score(X, y)
    return std_coef, intercept, r2, model

def evaluate_today_employees(today_df, std_coef, intercept, duration_col, emp_col, feature_cols):
    results = []
    for idx, row in today_df.iterrows():
        emp = row[emp_col]
        actual_time = row[duration_col]
        predicted = intercept + sum(std_coef[col] * row[col] for col in feature_cols)
        efficiency = predicted / actual_time if actual_time > 0 else 0
        over_time = actual_time - predicted
        
        std_minutes = sum(std_coef[col] * row[col] for col in feature_cols)
        capacity_per_hour = (std_minutes / actual_time) * 60 if actual_time > 0 else 0
        
        expected_breakdown = {col: std_coef[col] * row[col] for col in feature_cols}
        main_tasks = sorted(expected_breakdown.items(), key=lambda x: x[1], reverse=True)[:3]
        
        results.append({
            '员工ID': emp,
            '实际总用时(分钟)': actual_time,
            '预期总用时(分钟)': predicted,
            '效率(预期/实际)': efficiency,
            '超时(分钟)': over_time,
            '完成标准工时(分钟)': std_minutes,
            '产能(标准工时/小时)': capacity_per_hour,
            '主要工作项': ', '.join([f"{t[0]}({t[1]:.0f}分)" for t in main_tasks]),
            '是否低效': efficiency < EFFICIENCY_THRESHOLD
        })
    return pd.DataFrame(results)

def generate_suggestions(low_efficiency_df):
    suggestions = []
    for _, row in low_efficiency_df.iterrows():
        emp = row['员工ID']
        over = row['超时(分钟)']
        main_work = row['主要工作项']
        suggestions.append(f"{emp}：超时{over:.0f}分钟，主要耗时在{main_work}，建议优化该环节的操作流程或加强培训。")
    return suggestions

def predict_future(eval_df, std_coef, intercept, plan_df=None, hist_df=None, feature_cols=None, date_col=None):
    if plan_df is not None:
        plan_quantity = plan_df.set_index('工作项')['计划数量'].to_dict()
        total_pred_time = intercept
        breakdown = {}
        for task, qty in plan_quantity.items():
            if task in std_coef:
                t = std_coef[task] * qty
                total_pred_time += t
                breakdown[task] = t
        return total_pred_time, breakdown
    elif hist_df is not None and date_col and feature_cols:
        hist_df = hist_df.copy()
        hist_df['日期'] = pd.to_datetime(hist_df[date_col])
        last_week = hist_df[hist_df['日期'] >= (datetime.now() - timedelta(days=7))]
        if len(last_week) > 0:
            avg_weekly_qty = last_week[feature_cols].mean()
            pred_time = intercept + sum(std_coef[col] * avg_weekly_qty[col] for col in feature_cols)
            return pred_time, None
    return None, None

def main():
    print("="*70)
    print("仓储个人产能与团队计件绩效分析系统")
    print("="*70)
    
    if not os.path.exists(HISTORY_FILE):
        print(f"\n❌ 未找到历史数据文件 {HISTORY_FILE}")
        input("按回车键退出...")
        return
    
    hist_df, duration_col, emp_col, feature_cols, date_col = load_and_clean(HISTORY_FILE)
    print(f"历史数据: {len(hist_df)} 行，{hist_df[emp_col].nunique()} 名员工")
    
    std_coef, intercept, r2, model = get_standard_efficiency(hist_df, duration_col, feature_cols)
    print("\n📊 标准动态时效（分钟/单位）:")
    for task, coef in std_coef.items():
        print(f"  {task}: {coef:.4f}")
    print(f"每日固定耗时（截距）: {intercept:.2f} 分钟")
    print(f"模型拟合度 R² = {r2:.4f}")
    
    print("\n📐 个人产能公式（标准工时/小时）:")
    print("   完成标准工时(分钟) = Σ(各项作业数量 × 对应标准耗时)")
    print("   产能(标准工时/小时) = (完成标准工时 ÷ 实际总分钟) × 60")
    print("   团体总产能（计件制基础）= Σ 每位员工完成标准工时（总和）")
    
    if not os.path.exists(TODAY_DATA_FILE):
        print("\n❌ 未找到今日数据文件 today_data.xlsx")
        input("按回车键退出...")
        return
    
    today_df, _, _, _, _ = load_and_clean(TODAY_DATA_FILE)
    print(f"\n📅 今日共有 {len(today_df)} 名员工数据")
    
    eval_df = evaluate_today_employees(today_df, std_coef, intercept, duration_col, emp_col, feature_cols)
    print("\n📋 今日员工效率与产能:")
    print(eval_df.to_string(index=False))
    
    low_eff = eval_df[eval_df['是否低效'] == True]
    if len(low_eff) > 0:
        print(f"\n⚠️ 以下员工今日效率偏低（效率<{EFFICIENCY_THRESHOLD:.0%}）：")
        print(low_eff[['员工ID', '效率(预期/实际)', '超时(分钟)', '产能(标准工时/小时)']].to_string(index=False))
        suggestions = generate_suggestions(low_eff)
        print("\n💡 整改建议：")
        for s in suggestions:
            print(f"  • {s}")
    else:
        print("\n✅ 所有员工今日效率达标")
    
    total_actual = eval_df['实际总用时(分钟)'].sum()
    total_std_minutes = eval_df['完成标准工时(分钟)'].sum()
    team_capacity_per_hour = (total_std_minutes / total_actual) * 60 if total_actual > 0 else 0
    
    print("\n🏭 团队产能总计（团体计件制基础）：")
    print(f"  团队总实际工时：{total_actual/60:.1f} 小时")
    print(f"  团队总完成标准工时：{total_std_minutes/60:.2f} 标准小时")
    print(f"  团队平均产能：{team_capacity_per_hour:.2f} 标准工时/小时")
    print(f"  团体计件总产出（标准工时）：{total_std_minutes/60:.2f} 标准小时")
    
    plan_df = None
    if os.path.exists(TOMORROW_PLAN_FILE):
        plan_df = pd.read_excel(TOMORROW_PLAN_FILE)
    if plan_df is not None:
        pred_time, breakdown = predict_future(eval_df, std_coef, intercept, plan_df=plan_df)
        if pred_time:
            print("\n🔮 明日产能预测（基于您提供的计划量）：")
            print(f"  预计总工时：{pred_time:.0f} 分钟 ({pred_time/60:.1f} 小时)")
            if breakdown:
                print("  各工作项预计耗时:")
                for task, t in breakdown.items():
                    print(f"    {task}: {t:.0f} 分钟")
            total_std_tomorrow = sum(std_coef[task] * qty for task, qty in plan_df.set_index('工作项')['计划数量'].items() if task in std_coef)
            print(f"  预计完成标准工时：{total_std_tomorrow/60:.2f} 标准小时")
    else:
        pred_time, _ = predict_future(eval_df, std_coef, intercept, hist_df=hist_df, feature_cols=feature_cols, date_col=date_col)
        if pred_time:
            print("\n🔮 明日产能预测（基于近7天平均工作量）：")
            print(f"  预计总工时：{pred_time:.0f} 分钟 ({pred_time/60:.1f} 小时)")
    
    with pd.ExcelWriter(OUTPUT_REPORT) as writer:
        eval_df.to_excel(writer, sheet_name='今日员工效率与产能', index=False)
        if len(low_eff) > 0:
            low_eff.to_excel(writer, sheet_name='低效员工列表', index=False)
        std_df = pd.DataFrame({'工作项': std_coef.index, '标准时效(分钟/单位)': std_coef.values})
        std_df.to_excel(writer, sheet_name='标准动态时效', index=False)
        team_summary = pd.DataFrame({
            '指标': ['团队总实际工时(小时)', '团队总完成标准工时(小时)', '团队平均产能(标准工时/小时)', '团体计件总产出(标准小时)'],
            '数值': [total_actual/60, total_std_minutes/60, team_capacity_per_hour, total_std_minutes/60]
        })
        team_summary.to_excel(writer, sheet_name='团队产能总结', index=False)
    
    print(f"\n📄 详细报告已保存至: {OUTPUT_REPORT}")
    print("🎉 分析完成")
    input("按回车键退出...")

if __name__ == "__main__":
    main()