import pandas as pd

def process_csv(input_path: str, output_path: str) -> None:
    try:
        df = pd.read_csv(input_path, sep=";", encoding="utf-8")
    except FileNotFoundError:
        print(f"错误：文件未找到，请检查路径：{input_path}")
        return
    except Exception as e:
        print(f"读取文件失败：{e}")
        return
    print(f"\n原始文件列数：{len(df.columns)}")
    print("列名列表：", df.columns.tolist())
    print("\n数据前5行：")
    print(df.head())
    try:
        df.to_csv(output_path, index=False, encoding="utf-8")
        print(f"\n清洗后文件已保存至：{output_path}")
    except Exception as e:
        print(f"保存文件失败：{e}")
        return

if __name__ == "__main__":
    input_file = r"D:\论文\DEP\student-mat.csv"
    output_file = r"D:\论文\DEP\student-mat_cleaned.csv"
    process_csv(input_file, output_file)
