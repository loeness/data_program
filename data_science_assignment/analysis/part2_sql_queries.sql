# part2_sql_setup.py
import pandas as pd
import sqlite3
import os

print("=== Part 2: SQL分析 - 数据库设置 ===\n")

db_dir = r"C:\Users\Ethan Li\OneDrive - CUHK-Shenzhen\桌面\data_science_assignment\db"
os.makedirs(db_dir, exist_ok=True)

db_path = os.path.join(db_dir, "user_analysis.db")

try:
    users_df = pd.read_csv(r"C:\Users\Ethan Li\OneDrive - CUHK-Shenzhen\桌面\data_science_assignment\data\users.csv")
    events_df = pd.read_csv(r"C:\Users\Ethan Li\OneDrive - CUHK-Shenzhen\桌面\data_science_assignment\data\events.csv")
    
    # 转换日期格式（与Part 1一致）
    users_df['signup_date'] = pd.to_datetime(users_df['signup_date'])
    events_df['timestamp'] = pd.to_datetime(events_df['timestamp'], format='%Y/%m/%d %H:%M')
    
    print("数据加载成功")
except Exception as e:
    print(f"数据加载错误: {e}")
    exit()

# 创建SQLite数据库连接
try:
    conn = sqlite3.connect(db_path)
    print(f"数据库连接成功: {db_path}")
    
    # 将数据写入数据库表
    users_df.to_sql('users', conn, if_exists='replace', index=False)
    events_df.to_sql('events', conn, if_exists='replace', index=False)
    
    print("数据表创建成功:")
    print("  - users 表: 用户基本信息")
    print("  - events 表: 用户行为日志")
    
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    print(f"\n数据库中的表: {[table[0] for table in tables]}")
    
    cursor.execute("SELECT COUNT(*) FROM users;")
    user_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM events;")
    event_count = cursor.fetchone()[0]
    
    print(f"导入数据统计:")
    print(f"  - users 表: {user_count} 行")
    print(f"  - events 表: {event_count} 行")
    
    conn.close()
    print("\n数据库设置完成!")
    
except Exception as e:
    print(f"数据库操作错误: {e}")


# part2_sql_execution.py
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False


print("=== Part 2: SQL分析 - 查询执行与结果展示 ===\n")

# 数据库文件路径
db_path = r"C:\Users\Ethan Li\OneDrive - CUHK-Shenzhen\桌面\data_science_assignment\db\user_analysis.db"

try:
    conn = sqlite3.connect(db_path)
    print("数据库连接成功")
except Exception as e:
    print(f"数据库连接错误: {e}")
    exit()

# 查询1: 每天新注册用户数量
print("\n" + "="*60)
print("查询1: 每天新注册用户数量")
print("="*60)

query1 = """
SELECT 
    signup_date AS 注册日期,
    COUNT(user_id) AS 新注册用户数
FROM 
    users
GROUP BY 
    signup_date
ORDER BY 
    signup_date;
"""

df1 = pd.read_sql_query(query1, conn)
print(df1)

# 可视化查询1结果
plt.figure(figsize=(12, 6))
plt.plot(pd.to_datetime(df1['注册日期']), df1['新注册用户数'], 
         marker='o', linewidth=2, color='teal', markersize=4)
plt.title('每日新注册用户数量趋势\nDaily New User Registration Trend', 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('日期 Date', fontsize=12)
plt.ylabel('新注册用户数 New Registrations', fontsize=12)
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 查询2: 最近7天每天的活跃用户数
print("\n" + "="*60)
print("查询2: 最近7天每天的活跃用户数")
print("="*60)

query2 = """
SELECT 
    DATE(timestamp) AS 活动日期,
    COUNT(DISTINCT user_id) AS 活跃用户数
FROM 
    events
WHERE 
    DATE(timestamp) >= DATE('2025-05-08', '-6 days')
    AND DATE(timestamp) <= '2025-05-08'
GROUP BY 
    DATE(timestamp)
ORDER BY 
    活动日期;
"""

df2 = pd.read_sql_query(query2, conn)
print(df2)

# 可视化查询2结果
plt.figure(figsize=(10, 6))
bars = plt.bar(df2['活动日期'], df2['活跃用户数'], color='lightcoral', alpha=0.8)
plt.title('最近7天每日活跃用户数\nDaily Active Users (Last 7 Days)', 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('日期 Date', fontsize=12)
plt.ylabel('活跃用户数 Active Users', fontsize=12)
plt.xticks(rotation=45)

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# 查询3: 每个用户的事件总数和最常见的事件类型（显示前20个用户）
print("\n" + "="*60)
print("查询3: 用户事件统计(前20个用户)")
print("="*60)

query3 = """
WITH UserEventCounts AS (
    SELECT 
        user_id,
        COUNT(*) AS 事件总数
    FROM 
        events
    GROUP BY 
        user_id
),
UserMostFrequentEvent AS (
    SELECT 
        user_id,
        event_type AS 最常见事件类型,
        event_count,
        ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_count DESC) as rn
    FROM (
        SELECT 
            user_id,
            event_type,
            COUNT(*) AS event_count
        FROM 
            events
        GROUP BY 
            user_id, event_type
    )
)
SELECT 
    uec.user_id AS 用户ID,
    u.name AS 用户姓名,
    uec.事件总数,
    umfe.最常见事件类型,
    umfe.event_count AS 最常见事件次数
FROM 
    UserEventCounts uec
JOIN 
    users u ON uec.user_id = u.user_id
JOIN 
    UserMostFrequentEvent umfe ON uec.user_id = umfe.user_id AND umfe.rn = 1
ORDER BY 
    uec.事件总数 DESC
LIMIT 20;
"""

df3 = pd.read_sql_query(query3, conn)
print(df3)

# 查询4: 男性与女性用户的平均事件数
print("\n" + "="*60)
print("查询4: 性别与平均事件数分析")
print("="*60)

query4 = """
SELECT 
    u.gender AS 性别,
    COUNT(DISTINCT u.user_id) AS 用户数量,
    COUNT(e.timestamp) AS 总事件数,
    ROUND(CAST(COUNT(e.timestamp) AS FLOAT) / COUNT(DISTINCT u.user_id), 2) AS 平均事件数
FROM 
    users u
LEFT JOIN 
    events e ON u.user_id = e.user_id
GROUP BY 
    u.gender
ORDER BY 
    平均事件数 DESC;
"""

df4 = pd.read_sql_query(query4, conn)
print(df4)

# 可视化查询4结果
plt.figure(figsize=(10, 6))
bars = plt.bar(df4['性别'], df4['平均事件数'], 
               color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.8)
plt.title('不同性别用户的平均事件数\nAverage Events per User by Gender', 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('性别 Gender', fontsize=12)
plt.ylabel('平均事件数 Average Events', fontsize=12)

# 在柱状图上添加数值标签
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# 生成总结报告
print("\n" + "="*60)
print("Part 2: SQL分析总结报告")
print("="*60)

print(f" 查询执行概况:")
print(f"   • 成功执行 4 个主要SQL查询")
print(f"   • 数据库表: users ({len(users_df)} 用户), events ({len(events_df)} 事件)")
print(f"   • 分析时间范围: {df1['注册日期'].min()} 到 {df1['注册日期'].max()}")

print(f"\n 关键发现:")
print(f"   • 平均每日注册用户: {df1['新注册用户数'].mean():.1f} 人")
print(f"   • 最近7天平均活跃用户: {df2['活跃用户数'].mean():.1f} 人/天")
print(f"   • 最活跃用户事件数: {df3.iloc[0]['事件总数']} 次 (用户: {df3.iloc[0]['用户姓名']})")

print(f"\n 性别行为差异:")
for _, row in df4.iterrows():
    print(f"   • {row['性别']}: 平均 {row['平均事件数']} 事件/用户")

conn.close()
print(f"\n Part 2 SQL分析完成!")
print("="*60)