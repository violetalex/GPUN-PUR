#!/usr/bin/env python3
"""PURNet 郝现河4区块真实数据重建脚本
运行此脚本自动生成所有Excel数据文件（32口井×379天真实生产数据）
"""

import base64, gzip, json, os, openpyxl
from datetime import datetime, timedelta

B64 = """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"""

def gen(out="data/assets"):
    os.makedirs(out, exist_ok=True)
    D = json.loads(gzip.decompress(base64.b64decode(B64)))
    
    # 1. 井口位置
    for fn, wt in [("河4油井井口位置信息.xlsx","oil"),("河4水井井口位置信息.xlsx","water")]:
        wells = {k:v for k,v in D["loc"].items() if v["t"]==wt}
        wb = openpyxl.Workbook(); ws = wb.active
        ws.append(["井号","测量日期","坐标系","高程系","X纵坐标","Y横坐标"])
        for nm,info in wells.items():
            ws.append([nm,"2008-11-21","北京54(6度带)","1985国家高程基准",info["x"],info["y"]])
        wb.save(os.path.join(out,fn))
        print(f"  \u2705 {fn}: {len(wells)} 口")
    
    # 2. 对应关系
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["注水井","对应采油井"])
    for a,b in D["pairs"]: ws.append([a,b])
    wb.save(os.path.join(out,"河4油水井对应关系.xlsx"))
    print(f"  \u2705 对应关系: {len(D['pairs'])} 条")
    
    # 3. 采油井+注水井
    wd = os.path.join(out,"郝现河4区块油水井对应关系及注入采出(3)")
    os.makedirs(wd, exist_ok=True)
    
    prod_cols = ["井号","日期","油压","套压","表套压","回压","井口温度","产液量",
                 "产二氧化碳量","电压","电流","上行电流","下行电流","耗电量",
                 "产出液浓度","冲程","冲次","应开时间","转速","是否汽窜",
                 "汽窜对应注汽井","备注","备注代码","备注代码1","体积产液量",
                 "进站压力","掺液介质","掺液量","掺液温度","掺液压力","扣液量",
                 "扣油量","扣水量","主机电压","非停关井说明","大事纪要","日历时间"]
    
    for nm, w in D["prod"].items():
        wb = openpyxl.Workbook(); ws = wb.active
        ws.append([f"{nm}采油井"]); ws.append(prod_cols); ws.append([""]*37)
        st = datetime.strptime(w["d"],"%Y-%m-%d")
        for i in range(len(w["l"])):
            d = (st+timedelta(days=i)).strftime("%Y-%m-%d")
            row = [""]*37; row[0]=nm; row[1]=d; row[2]=w["p"][i]; row[7]=w["l"][i]; row[24]=w["l"][i]
            ws.append(row)
        wb.save(os.path.join(wd,f"{nm}采油井.xlsx"))
    
    inj_cols = ["井号","日期","油压","套压","泵压","干压","注水量","溢流量"]
    for nm,w in D["inj"].items():
        wb = openpyxl.Workbook(); ws = wb.active
        ws.append([f"{nm}注水井"]); ws.append(inj_cols); ws.append([""]*8)
        st = datetime.strptime(w["d"],"%Y-%m-%d")
        for i in range(len(w["i"])):
            d = (st+timedelta(days=i)).strftime("%Y-%m-%d")
            ws.append([nm,d,w["p"][i],"","","",w["i"][i],""])
        wb.save(os.path.join(wd,f"{nm}注水井.xlsx"))
    
    print(f"  \u2705 采油井: {len(D['prod'])} 口, 注水井: {len(D['inj'])} 口")
    print(f"\n\\U0001f389 完成！数据已生成到 {os.path.abspath(out)}/")

if __name__ == "__main__":
    import sys
    gen(sys.argv[1] if len(sys.argv)>1 else "data/assets")
