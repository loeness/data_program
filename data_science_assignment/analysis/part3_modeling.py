# part3_modeling.py
import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False
print("=== Part 3: 用户行为建模 - 高活跃用户预测 ===\n")

# 1. 数据准备和特征工程

print("1. 数据准备和特征工程...")

db_path = r"C:\Users\Ethan Li\OneDrive - CUHK-Shenzhen\桌面\data_science_assignment\db\user_analysis.db"
conn = sqlite3.connect(db_path)

# 获取用户基本信息和事件统计
query = """
WITH user_events AS (
    SELECT 
        u.user_id,
        u.age,
        u.gender,
        u.signup_date,
        COUNT(e.timestamp) as total_events,
        SUM(CASE WHEN e.event_type = 'login' THEN 1 ELSE 0 END) as login_count,
        SUM(CASE WHEN e.event_type = 'logout' THEN 1 ELSE 0 END) as logout_count,
        SUM(CASE WHEN e.event_type = 'view_content' THEN 1 ELSE 0 END) as view_content_count,
        SUM(CASE WHEN e.event_type = 'click_ad' THEN 1 ELSE 0 END) as click_ad_count,
        SUM(CASE WHEN e.event_type = 'purchase' THEN 1 ELSE 0 END) as purchase_count,
        MIN(e.timestamp) as first_event_time,
        MAX(e.timestamp) as last_event_time,
        COUNT(DISTINCT DATE(e.timestamp)) as active_days,
        JULIANDAY(MAX(e.timestamp)) - JULIANDAY(u.signup_date) as days_since_signup
    FROM users u
    LEFT JOIN events e ON u.user_id = e.user_id
    GROUP BY u.user_id, u.age, u.gender, u.signup_date
)
SELECT 
    *,
    CASE 
        WHEN total_events = 0 THEN 0
        ELSE ROUND(login_count * 1.0 / total_events, 4) 
    END as login_ratio,
    CASE 
        WHEN total_events = 0 THEN 0
        ELSE ROUND(view_content_count * 1.0 / total_events, 4) 
    END as view_content_ratio,
    CASE 
        WHEN total_events = 0 THEN 0
        ELSE ROUND(click_ad_count * 1.0 / total_events, 4) 
    END as click_ad_ratio,
    CASE 
        WHEN total_events = 0 THEN 0
        ELSE ROUND(purchase_count * 1.0 / total_events, 4) 
    END as purchase_ratio
FROM user_events
WHERE total_events > 0  -- 只考虑有行为的用户
"""

df = pd.read_sql_query(query, conn)
conn.close()

print(f"数据加载完成: {df.shape[0]} 个用户, {df.shape[1]} 个特征")

# 2. 定义高活跃用户

print("\n2. 定义高活跃用户...")

# 方法1: 基于总事件数的百分位数
high_activity_threshold = df['total_events'].quantile(0.75)  # 前25%为高活跃用户
df['is_high_activity'] = (df['total_events'] >= high_activity_threshold).astype(int)

# 方法2: 基于活跃天数和事件频率的综合评分（备选方案）
df['activity_score'] = (
    df['total_events'] * 0.6 + 
    df['active_days'] * 0.3 + 
    df['purchase_count'] * 0.1  # 购买行为额外加权
)

# 显示高活跃用户定义标准
print(f"高活跃用户定义标准:")
print(f"  • 总事件数阈值: {high_activity_threshold:.0f} 次 (75%分位数)")
print(f"  • 高活跃用户数量: {df['is_high_activity'].sum()} 人")
print(f"  • 高活跃用户比例: {df['is_high_activity'].mean():.2%}")

# 可视化高活跃用户分布
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.hist(df['total_events'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
plt.axvline(high_activity_threshold, color='red', linestyle='--', linewidth=2, 
           label=f'高活跃阈值 ({high_activity_threshold:.0f})')
plt.title('用户总事件数分布\nTotal Events Distribution', fontsize=12, fontweight='bold')
plt.xlabel('总事件数')
plt.ylabel('用户数量')
plt.legend()

plt.subplot(1, 3, 2)
activity_counts = df['is_high_activity'].value_counts()
colors = ['lightcoral', 'lightgreen']
plt.pie(activity_counts.values, labels=['低活跃', '高活跃'], autopct='%1.1f%%', 
        colors=colors, startangle=90)
plt.title('高活跃用户比例\nHigh Activity User Ratio', fontsize=12, fontweight='bold')

plt.subplot(1, 3, 3)
# 按性别分组的高活跃用户比例
gender_activity = df.groupby('gender')['is_high_activity'].mean()
bars = plt.bar(gender_activity.index, gender_activity.values, 
               color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.8)
plt.title('各性别高活跃用户比例\nHigh Activity Ratio by Gender', fontsize=12, fontweight='bold')
plt.xlabel('性别')
plt.ylabel('高活跃用户比例')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2%}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()


# 3. 特征工程

print("\n3. 特征工程...")

# 创建特征数据集
features = df.copy()

# 编码分类变量
label_encoders = {}
categorical_columns = ['gender']

for col in categorical_columns:
    le = LabelEncoder()
    features[col] = le.fit_transform(features[col])
    label_encoders[col] = le
    print(f"  • {col} 编码完成: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 选择特征列
feature_columns = [
    'age', 'gender', 
    'total_events', 'active_days', 'days_since_signup',
    'login_ratio', 'view_content_ratio', 'click_ad_ratio', 'purchase_ratio',
    'login_count', 'view_content_count', 'click_ad_count', 'purchase_count'
]

X = features[feature_columns]
y = features['is_high_activity']

print(f"特征矩阵形状: {X.shape}")
print(f"目标变量分布:\n{y.value_counts()}")

# 特征相关性分析
plt.figure(figsize=(12, 10))
correlation_matrix = X.corrwith(y).sort_values(ascending=False)

plt.subplot(2, 1, 1)
bars = plt.barh(range(len(correlation_matrix)), correlation_matrix.values,
                color='lightseagreen', alpha=0.8)
plt.title('特征与高活跃度的相关性\nFeature Correlation with High Activity', 
          fontsize=14, fontweight='bold', pad=20)

short_names = []
for name in correlation_matrix.index:
    if len(name) > 15:  
        short_names.append(name[:12] + '...')
    else:
        short_names.append(name)

plt.yticks(range(len(correlation_matrix)), short_names, fontsize=9)
plt.xlabel('相关系数')

plt.subplots_adjust(left=0.3) 

for i, bar in enumerate(bars):
    width = bar.get_width()
    label_x = min(width + 0.01, 0.95)  # 限制最大位置
    plt.text(label_x, bar.get_y() + bar.get_height()/2,
             f'{width:.3f}', ha='left', va='center', 
             fontsize=9, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", 
                                                     facecolor="white", 
                                                     alpha=0.8))

plt.subplot(2, 1, 2)
corr_matrix = X.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.2f', cbar_kws={"shrink": .8},
            annot_kws={'size': 7, 'weight': 'bold'}, 
            vmin=-1, vmax=1,  
            linewidths=0.5)  

plt.title('特征间相关性热力图\nFeature Correlation Heatmap', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

# 4. 模型训练和评估

print("\n4. 模型训练和评估...")

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"训练集: {X_train.shape[0]} 样本")
print(f"测试集: {X_test.shape[0]} 样本")

# 创建模型管道
models = {
    'Random Forest': Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
    ]),
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
}

# 超参数网格
param_grids = {
    'Random Forest': {
        'classifier__n_estimators': [50, 100, 200],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5, 10]
    },
    'Logistic Regression': {
        'classifier__C': [0.1, 1, 10],
        'classifier__penalty': ['l2']
    }
}

# 训练和评估模型
results = {}
best_models = {}

for model_name in models:
    print(f"\n{'='*40}")
    print(f"训练模型: {model_name}")
    print(f"{'='*40}")
    
    # 网格搜索
    grid_search = GridSearchCV(
        models[model_name], 
        param_grids[model_name], 
        cv=5, 
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    # 保存最佳模型
    best_models[model_name] = grid_search.best_estimator_
    
    # 预测
    y_pred = grid_search.predict(X_test)
    y_pred_proba = grid_search.predict_proba(X_test)[:, 1]
    
    # 评估指标
    accuracy = grid_search.score(X_test, y_test)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    results[model_name] = {
        'best_params': grid_search.best_params_,
        'accuracy': accuracy,
        'auc_score': auc_score,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"最佳参数: {grid_search.best_params_}")
    print(f"测试集准确率: {accuracy:.4f}")
    print(f"测试集AUC: {auc_score:.4f}")
    print(f"\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=['低活跃', '高活跃']))


# 5. 模型比较和可视化


print("\n5. 模型比较和可视化...")

# 模型性能比较
plt.figure(figsize=(15, 5))

# 准确率比较
plt.subplot(1, 3, 1)
model_names = list(results.keys())
accuracies = [results[name]['accuracy'] for name in model_names]
auc_scores = [results[name]['auc_score'] for name in model_names]

bars1 = plt.bar(model_names, accuracies, color='lightblue', alpha=0.8, label='准确率')
plt.title('模型准确率比较\nModel Accuracy Comparison', fontsize=14, fontweight='bold',pad=20)
plt.ylabel('准确率')
plt.ylim(0, 1)
for bar in bars1:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontweight='bold')

# AUC比较
plt.subplot(1, 3, 2)
bars2 = plt.bar(model_names, auc_scores, color='lightgreen', alpha=0.8, label='AUC')
plt.title('模型AUC比较\nModel AUC Comparison', fontsize=14, fontweight='bold',pad=20)
plt.ylabel('AUC Score')
plt.ylim(0, 1)
for bar in bars2:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontweight='bold')

# ROC曲线
plt.subplot(1, 3, 3)
for model_name in results:
    fpr, tpr, _ = roc_curve(y_test, results[model_name]['y_pred_proba'])
    plt.plot(fpr, tpr, linewidth=2, 
             label=f'{model_name} (AUC = {results[model_name]["auc_score"]:.3f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
plt.title('ROC曲线比较\nROC Curves Comparison', fontsize=14, fontweight='bold',pad=20)
plt.xlabel('假正率 False Positive Rate')
plt.ylabel('真正率 True Positive Rate')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 混淆矩阵
best_model_name = max(results.keys(), key=lambda x: results[x]['auc_score'])
best_model = best_models[best_model_name]

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, results[best_model_name]['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['预测低活跃', '预测高活跃'],
            yticklabels=['实际低活跃', '实际高活跃'])
plt.title(f'{best_model_name} 混淆矩阵\nConfusion Matrix', fontsize=14, fontweight='bold')

# 特征重要性（如果是随机森林）
if best_model_name == 'Random Forest':
    plt.subplot(1, 2, 2)
    feature_importance = best_model.named_steps['classifier'].feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_columns,
        'importance': feature_importance
    }).sort_values('importance', ascending=True)
    
    plt.barh(feature_importance_df['feature'], feature_importance_df['importance'],
             color='lightcoral', alpha=0.8)
    plt.title(f'{best_model_name} 特征重要性\nFeature Importance', fontsize=14, fontweight='bold')
    plt.xlabel('重要性')

plt.tight_layout()
plt.show()


# 6. 模型解释和业务洞察


print("\n6. 模型解释和业务洞察...")

# 选择最佳模型进行深入分析
print(f"\n最佳模型: {best_model_name}")
print(f"最佳模型AUC: {results[best_model_name]['auc_score']:.4f}")

# 高活跃用户特征分析
high_activity_users = df[df['is_high_activity'] == 1]
low_activity_users = df[df['is_high_activity'] == 0]

print(f"\n 高活跃用户特征分析:")
print(f"   • 平均年龄: {high_activity_users['age'].mean():.1f} 岁")
print(f"   • 平均总事件数: {high_activity_users['total_events'].mean():.1f} 次")
print(f"   • 平均活跃天数: {high_activity_users['active_days'].mean():.1f} 天")
print(f"   • 平均购买次数: {high_activity_users['purchase_count'].mean():.1f} 次")

print(f"\n 低活跃用户特征分析:")
print(f"   • 平均年龄: {low_activity_users['age'].mean():.1f} 岁")
print(f"   • 平均总事件数: {low_activity_users['total_events'].mean():.1f} 次")
print(f"   • 平均活跃天数: {low_activity_users['active_days'].mean():.1f} 天")
print(f"   • 平均购买次数: {low_activity_users['purchase_count'].mean():.1f} 次")

# 关键特征对比
key_features = ['total_events', 'active_days', 'purchase_count', 'login_ratio', 'view_content_ratio']
comparison_data = []

for feature in key_features:
    high_mean = high_activity_users[feature].mean()
    low_mean = low_activity_users[feature].mean()
    comparison_data.append({
        'feature': feature,
        'high_activity': high_mean,
        'low_activity': low_mean,
        'difference': high_mean - low_mean,
        'ratio': high_mean / low_mean if low_mean > 0 else float('inf')
    })

comparison_df = pd.DataFrame(comparison_data)
print(f"\n🔍 关键特征对比:")
print(comparison_df.round(3))

# 7. 总结报告

print("\n" + "="*60)
print("Part 3: 用户行为建模总结报告")
print("="*60)

print(f"项目目标: 预测用户是否为高活跃用户")
print(f"   • 高活跃用户定义: 总事件数 ≥ {high_activity_threshold:.0f} 次")
print(f"   • 高活跃用户比例: {df['is_high_activity'].mean():.2%}")

print(f"\n 特征工程:")
print(f"   • 特征数量: {len(feature_columns)} 个")
print(f"   • 样本数量: {X.shape[0]} 个用户")
print(f"   • 主要特征类别: 人口统计、行为频率、行为比例")

print(f"\n 模型表现:")
for model_name, result in results.items():
    print(f"   • {model_name}:")
    print(f"     - 准确率: {result['accuracy']:.4f}")
    print(f"     - AUC: {result['auc_score']:.4f}")

print(f"\n 关键发现:")
print(f"   • 最相关特征: {correlation_matrix.index[0]} (相关系数: {correlation_matrix.iloc[0]:.3f})")
print(f"   • 高活跃用户平均事件数: {high_activity_users['total_events'].mean():.1f} 次")
print(f"   • 低活跃用户平均事件数: {low_activity_users['total_events'].mean():.1f} 次")

print(f"\n 业务洞察:")
print(f"   • 高活跃用户的行为频率显著高于低活跃用户")
print(f"   • 购买行为比例是区分用户活跃度的重要指标")
print(f"   • 活跃天数与用户留存密切相关")

print(f"\n 改进建议:")
print(f"   • 收集更多时间序列特征（如会话时长、访问频率等）")
print(f"   • 考虑用户生命周期价值(LTV)作为连续目标变量")
print(f"   • 尝试深度学习模型处理复杂的行为模式")

print(f"\n Part 3 用户行为建模完成!")
print("="*60)

# 保存模型和结果
import joblib
import os

# 创建模型保存目录
model_dir = r"C:\Users\Ethan Li\OneDrive - CUHK-Shenzhen\桌面\data_science_assignment\models"
os.makedirs(model_dir, exist_ok=True)

# 保存最佳模型
model_path = os.path.join(model_dir, "high_activity_model.pkl")
joblib.dump(best_models[best_model_name], model_path)

# 保存特征工程结果
feature_importance_path = os.path.join(model_dir, "feature_importance.csv")
feature_importance_df.to_csv(feature_importance_path, index=False, encoding='utf-8-sig')

print(f"\n 模型和结果已保存:")
print(f"   • 最佳模型: {model_path}")
print(f"   • 特征重要性: {feature_importance_path}")