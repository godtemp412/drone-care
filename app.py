"""
无人机使用管家 · DroneCare
从"买回来怎么用"出发：起飞前判断能不能飞、飞完看飞得怎么样、出问题知道怎么处理、长期知道什么时候保养。

运行：streamlit run app.py
"""
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from html import escape

sys.path.insert(0, str(Path(__file__).parent))
from db import DB

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = __import__("pathlib").Path(__file__).parent / "data"

st.set_page_config(page_title="DroneCare · 无人机使用管家", page_icon="🛰️", layout="wide")

CYAN = "#93B4FF"
TEAL = "#4D6BFE"

CSS = """
<style>
:root{
 --ink:#16181C;--body:#4B5563;--mut:#8A919E;--line:#E8EAED;--paper:#FFFFFF;--sub:#F7F8FA;
 --blue:#4D6BFE;--blue-deep:#3B5BF6;--blue-soft:#EEF1FF;--green:#16A34A;--amber:#D97706;--red:#DC2626;--steel:#64748B;
}
html{background:#F4F7FF}
html,body{font-family:"Inter","SF Pro Text","PingFang SC","Noto Sans SC","Microsoft YaHei",sans-serif}
[data-testid="stIconMaterial"]{font-family:"Material Symbols Rounded","Material Icons",sans-serif!important;font-style:normal;font-weight:400!important;letter-spacing:0!important}
.stApp{background:#fff;background-image:radial-gradient(1100px 380px at 18% -12%,#F2F5FF 0%,rgba(255,255,255,0) 62%)}
.block-container{max-width:1240px;padding:42px 38px 64px}
.top-band{height:22px;margin:0 0 10px;border-radius:7px;overflow:hidden;background-image:
 radial-gradient(520px 80px at 8% -60%,rgba(77,107,254,.16),rgba(255,255,255,0) 70%),
 radial-gradient(circle at 1px 1px,rgba(77,107,254,.10) 1px,rgba(255,255,255,0) 0);
 background-size:auto,20px 20px;
 -webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 7%,#000 92%,transparent 100%);
 mask-image:linear-gradient(90deg,transparent 0%,#000 7%,#000 92%,transparent 100%)}
.top-band:before{content:"";position:absolute;left:8%;right:8%;top:50%;height:1px;background:linear-gradient(90deg,rgba(77,107,254,0),rgba(77,107,254,.20) 18%,rgba(77,107,254,.20) 82%,rgba(77,107,254,0))}
.top-band:after{content:"";position:absolute;inset:0;background-image:
 radial-gradient(circle at 14% 50%,rgba(77,107,254,.40) 0 2px,rgba(255,255,255,0) 2.5px),
 radial-gradient(circle at 50% 50%,rgba(77,107,254,.25) 0 1.5px,rgba(255,255,255,0) 2px),
 radial-gradient(circle at 86% 50%,rgba(77,107,254,.40) 0 2px,rgba(255,255,255,0) 2.5px)}
/* 顶部任务条：轻科幻，不抢工作区 */
.ops-rail{position:relative;display:flex;align-items:center;justify-content:space-between;gap:14px;min-height:46px;padding:8px 12px 8px 10px;margin:0 0 10px;border:1px solid #DFE5F3;border-radius:9px;background:
 linear-gradient(100deg,rgba(247,250,255,.96),rgba(255,255,255,.98) 58%,rgba(246,249,255,.9)),
 radial-gradient(300px 60px at 12% 0%,rgba(77,107,254,.10),transparent 70%);
 overflow:hidden}
.ops-rail:before{content:"";position:absolute;inset:0;pointer-events:none;background-image:
 linear-gradient(rgba(77,107,254,.045) 1px,transparent 1px),
 linear-gradient(90deg,rgba(77,107,254,.045) 1px,transparent 1px);
 background-size:17px 17px;mask-image:linear-gradient(90deg,transparent 0%,#000 30%,#000 80%,transparent 100%)}
.ops-rail:after{content:"";position:absolute;top:0;bottom:0;width:28%;left:-30%;pointer-events:none;background:linear-gradient(90deg,transparent,rgba(77,107,254,.12),transparent);transform:skewX(-18deg);animation:opsScan 7s linear infinite}
@keyframes opsScan{0%{left:-30%}55%,100%{left:115%}}
.ops-brand{display:flex;align-items:center;gap:9px;min-width:0;position:relative;z-index:1}
.ops-mark{width:27px;height:27px;flex:none;border:1px solid rgba(77,107,254,.32);border-radius:7px;background:rgba(255,255,255,.7);display:grid;place-items:center}
.ops-mark svg{width:19px;height:19px;stroke:#4D6BFE;fill:none;stroke-width:1.1}
.ops-mark .sweep{transform-origin:50% 50%;animation:opsSweep 8s linear infinite}
@keyframes opsSweep{to{transform:rotate(360deg)}}
.ops-brand b{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;letter-spacing:.10em;color:#24324E;line-height:1.1}
.ops-brand em{font-style:normal;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:8.5px;letter-spacing:.16em;color:#7A87A2;margin-top:3px;display:block}
.ops-brand .ver{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:8.5px;color:#98A2B3;border-left:1px solid #E1E7F4;padding-left:8px;margin-left:1px}
.ops-meta{display:flex;align-items:center;gap:7px;flex-wrap:wrap;justify-content:flex-end;position:relative;z-index:1}
.ops-mono,.ops-chip{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:9.5px;letter-spacing:.04em;color:#73809A;text-decoration:none!important;background:rgba(255,255,255,.72);border:1px solid #E2E8F5;border-radius:5px;padding:5px 7px;white-space:nowrap;transition:border-color .16s ease,background .16s ease}
.ops-chip{display:inline-flex;align-items:center;gap:5px}
.ops-chip:hover{border-color:#B8C6FF;background:#fff;color:#3B5BF6}
.ops-chip span{color:#9AA5B8;margin-right:4px}
.ops-chip b{color:#26344F;font-weight:650;letter-spacing:0}
.ops-sys.ok b{color:#15803D}
.ops-sys.warn b{color:#B45309}
.ops-switch{font-size:10px;color:#4D6BFE!important;text-decoration:none!important;border-bottom:1px solid rgba(77,107,254,.25);padding:0 1px 2px;white-space:nowrap}
.ops-switch:hover{border-color:#4D6BFE}
.ops-alert{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 11px;margin:0 0 13px;border:1px solid #F1DFC3;border-left:2px solid #D97706;border-radius:6px;background:#FFFCF5;font-size:11.8px;line-height:1.55;color:#76521C}
.ops-alert .pulse{width:6px;height:6px;border-radius:50%;background:#D97706;box-shadow:0 0 0 3px rgba(217,119,6,.12);flex:none}
.ops-alert b{font-size:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.08em;color:#A16207;text-transform:uppercase}
.ops-alert span{color:#76521C}
.ops-alert a{margin-left:auto;color:#B45309!important;font-size:10.5px;text-decoration:none!important;border-bottom:1px solid rgba(180,83,9,.3);white-space:nowrap}
.ops-alert a:hover{border-color:#B45309}
.ops-alert.ok{border-color:#CFEBDD;border-left-color:#16A34A;background:#F5FCF8;color:#3D6B54}
.ops-alert.ok .pulse{background:#16A34A;box-shadow:0 0 0 3px rgba(22,163,74,.12)}
.ops-alert.ok b{color:#15803D}.ops-alert.ok a{color:#15803D!important;border-color:rgba(22,163,74,.3)}
.head-action{display:inline-flex;align-items:center;gap:8px;font-size:11px;font-weight:600;color:#3352E8!important;text-decoration:none!important;background:#EEF2FF;border:1px solid #CBD7FF;border-radius:6px;padding:7px 10px;white-space:nowrap;transition:background .16s ease,border-color .16s ease,transform .16s ease}
.head-action:hover{background:#E4EBFF;border-color:#AFC0FF;transform:translateY(-1px)}
.head-action span{font-family:ui-monospace,monospace;color:#7D91E8;font-size:12px}
.ph-side{display:flex;flex-direction:column;align-items:flex-end;gap:7px;min-width:max-content}
.ops-rail .ops-alert{margin:0}

@view-transition{navigation:auto}
@keyframes dcOut{to{opacity:.55;transform:translateY(-2px)}}
@keyframes dcIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
::view-transition-old(root){animation:dcOut .14s ease both}
::view-transition-new(root){animation:dcIn .26s cubic-bezier(.22,.61,.36,1) both}
h1,h2,h3,h4,p,li,label{letter-spacing:-.005em}
p,li{line-height:1.72}

/* 航前清单：整行可点，扩大触控热区 */
[data-testid="stElementContainer"]:has([data-testid="stCheckbox"]){width:100%!important}
[data-testid="stCheckbox"]{width:100%!important;flex:1 1 auto!important}
[data-testid="stCheckbox"] label{display:flex!important;align-items:center!important;width:100%!important;min-height:36px!important;padding:5px 7px!important;border-radius:7px!important;cursor:pointer!important;transition:background .15s ease}
[data-testid="stCheckbox"] label:hover{background:#F4F6FF}
[data-testid="stCheckbox"] label p{font-size:13px!important;cursor:pointer!important}
[data-testid="stCheckbox"] input{cursor:pointer!important}
/* 航前清单：按钮式整行确认，鼠标/触屏都不会点空 */
[class*="st-key-ckbtn_"] button{display:flex!important;justify-content:flex-start!important;align-items:center!important;text-align:left!important;width:100%!important;min-height:40px!important;padding:6px 10px!important;border:0!important;background:transparent!important;box-shadow:none!important;color:var(--ink)!important;border-radius:7px!important;font-size:13px!important;transition:background .15s ease}
[class*="st-key-ckbtn_"] button:hover{background:#F4F6FF!important}
[class*="st-key-ckbtn_"] button:active, [class*="st-key-ckbtn_"] button:focus:not(:active){background:transparent!important}
[class*="st-key-ckbtn_"] button:focus-visible{outline:2px solid #4D6BFE!important;outline-offset:1px!important}
[class*="st-key-ckbtn_"] button::before{content:"";width:18px;height:18px;flex:none;margin:0 9px 0 0;border:1.5px solid #C9D2FF;border-radius:5px;background:#fff;box-sizing:border-box;display:flex;align-items:center;justify-content:center;color:#fff;font-size:13px;line-height:1;font-weight:700}
[class*="st-key-ckbtn_on_"] button::before{content:"✓";background:#4D6BFE;border-color:#4D6BFE}
[class*="st-key-ckbtn_"] button p{font-size:13px!important;line-height:1.45!important;color:var(--ink)!important;margin:0!important;white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
[class*="st-key-ckbtn_"] button .stMarkdownEllipsis{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;display:block!important}
[class*="st-key-ckbtn_"] button > div{width:100%!important;justify-content:flex-start!important;text-align:left!important}
[class*="st-key-ckbtn_"] button [data-testid="stMarkdownContainer"]{width:100%!important;text-align:left!important}
[class*="st-key-ckbtn_"] button [data-testid="stMarkdownContainer"] p{text-align:left!important}
[class*="st-key-ckbtn_"] button:focus{border:0!important;box-shadow:none!important;background:transparent!important}
[class*="st-key-ckbtn_"] button[kind="tertiary"], [class*="st-key-ckbtn_"] button[data-testid="stBaseButton-tertiary"]{border:0!important;background:transparent!important;box-shadow:none!important;border-radius:7px!important}
[class*="st-key-ckbtn_"] button:active{background:#EEF1FF!important}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line);min-width:236px;max-width:236px}
[data-testid="stSidebar"]>div:first-child{padding-top:0}
[data-testid="stSidebarContent"]{padding:16px 14px 20px}
[data-testid="stSidebar"] *{color:var(--body)}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button{color:var(--mut)}
[data-testid="collapsedControl"]{color:var(--body)!important}

/* sidebar */
.sbrand{display:flex;align-items:center;gap:10px;padding:6px 8px 16px}
.sbrand .mark{width:30px;height:30px;border-radius:8px;background:var(--blue);display:grid;place-items:center;flex:none}
.sbrand .mark svg{width:19px;height:19px}
.sbrand b{display:block;font-size:15px;font-weight:700;color:var(--ink);line-height:1.2}
.sbrand small{display:block;font-size:10px;color:var(--mut);margin-top:2px}
.snav{display:flex;flex-direction:column;gap:2px;margin:2px 0 12px}
.snav a{display:flex;align-items:center;gap:9px;padding:8px 10px;border-radius:8px;font-size:13px;color:#5B6472;text-decoration:none!important;line-height:1.2;transition:background .18s ease,color .18s ease,transform .18s ease}
.snav a svg{width:16px;height:16px;flex:none;stroke:#8A919E;stroke-width:1.5;fill:none}
.snav a:hover{background:var(--sub);color:var(--ink);transform:translateX(2px)}
.snav a.on{background:var(--blue-soft);color:var(--blue);font-weight:600}
.snav a.on svg{stroke:var(--blue)}
.snav-sec{font-size:10.5px;letter-spacing:.08em;color:var(--mut);padding:8px 10px 4px;text-transform:uppercase}
.side-bottom{margin-top:16px;padding-top:14px;border-top:1px solid var(--line)}
.side-label{font-size:10.5px;letter-spacing:.06em;color:var(--mut);margin:0 2px 6px}
[data-testid="stSidebar"] [data-baseweb="select"]{background:var(--sub)!important;border:1px solid var(--line)!important;border-radius:8px!important}
[data-testid="stSidebar"] [data-baseweb="select"] *{font-size:12.5px!important}
.side-prof{background:var(--sub);border:1px solid var(--line);border-radius:8px;padding:11px 12px;margin-top:10px}
.side-prof .nm{font-size:13px;font-weight:600;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.side-prof .mt{font-size:10.5px;color:var(--mut);margin-top:3px;line-height:1.6;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.side-bar{height:3px;border-radius:3px;background:#E5E8EE;margin:9px 0 5px;overflow:hidden}
.side-bar span{display:block;height:3px;background:var(--blue)}
.side-note{font-size:10.5px;color:var(--mut);line-height:1.65;margin-top:10px}

/* page header */
.page-head{border-bottom:1px solid var(--line);padding:0 0 16px;margin:0 0 20px}
.crumb{display:flex;align-items:center;justify-content:space-between;gap:12px;font-size:11px;color:var(--mut)}
.crumb .l{display:flex;align-items:center;gap:7px}
.crumb b{color:var(--blue);font-weight:600}
.ph-profile{font-size:11px;color:#5B6472;text-decoration:none!important;background:var(--sub);border:1px solid var(--line);border-radius:6px;padding:6px 10px;white-space:nowrap;margin-top:2px}
.ph-profile:hover{border-color:#C9D2FF;color:var(--blue)}
.ph-main{flex:1;min-width:0}
.ph-row{display:flex;justify-content:space-between;align-items:flex-start;gap:18px;margin-top:9px}
.page-head .ph-title{font-size:26px;font-weight:650;color:var(--ink);margin:0;letter-spacing:-.025em;line-height:1.3}
.page-head p{font-size:13px;color:var(--body);line-height:1.7;max-width:660px;margin:7px 0 0}
.ph-tools{display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-start;padding-top:7px}
.tag{font-size:10.5px;color:#6C778B;background:transparent;border:0;padding:0;white-space:nowrap;display:inline-flex;align-items:center}
.tag + .tag:before{content:'·';margin:0 7px;color:#C3C8D0}

/* blocks */
.hud{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:0 0 20px}
.hud-item{background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px 16px;min-width:0}
.hud-item span{display:block;font-size:10px;letter-spacing:.06em;color:var(--mut);margin-bottom:7px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-transform:uppercase}
.hud-item b{font-size:18px;color:var(--ink);font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block}
.calc-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:10px 0 4px}
.calc-card{background:#fff;border:1px solid var(--line);border-radius:9px;padding:15px 16px}
.calc-card span{display:block;font-size:10.5px;letter-spacing:.05em;color:var(--mut);text-transform:uppercase}
.calc-card b{display:block;font-size:27px;line-height:1.15;letter-spacing:-.03em;color:var(--ink);margin:6px 0 2px;font-weight:700}
.calc-card b i{font-style:normal;font-size:12.5px;font-weight:500;color:var(--mut);margin-left:3px;letter-spacing:0}
.calc-card em{display:block;font-style:normal;font-size:11.5px;line-height:1.45;color:#15803D;margin-top:5px;white-space:normal}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin:0 0 12px;transition:border-color .15s ease,box-shadow .15s ease}
.card:hover{border-color:#C9D2FF;box-shadow:0 4px 14px -10px rgba(77,107,254,.35)}
.card .card-t{font-size:14px;font-weight:600;color:var(--ink);margin:0 0 7px}
.card p{font-size:12.8px;color:#525A66;margin:0;line-height:1.75}
.verdict{background:#fff;border:1px solid var(--line);border-left:3px solid var(--blue);border-radius:8px;padding:18px 20px;margin:8px 0 14px}
.v-safe{border-left-color:var(--green)}.v-warn{border-left-color:var(--amber)}.v-stop{border-left-color:var(--red)}
.verdict .lv{font-size:10px;letter-spacing:.08em;color:var(--mut);margin-bottom:8px;text-transform:uppercase}
.verdict .verdict-t{font-size:19px;color:var(--ink);margin:0 0 6px;font-weight:650;letter-spacing:-.02em}
.verdict p{font-size:12.8px;color:#525A66;margin:0;line-height:1.75}
.sec{display:flex;align-items:center;justify-content:space-between;font-size:16px;font-weight:650;color:var(--ink);margin:28px 0 12px;letter-spacing:-.01em}
.sec .dot{display:none}
.sec:after{content:"";flex:1;height:1px;background:var(--line);margin-left:12px}
.kv{font-size:11px;line-height:1.9;color:var(--mut)}
.ring{width:154px;height:154px;border-radius:50%;background:conic-gradient(var(--blue) calc(var(--p)*1%),#EDF0F5 0);display:flex;align-items:center;justify-content:center;margin:6px auto 2px}
.ring .in{width:112px;height:112px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center}
.ring b{font-size:30px;line-height:1;color:var(--ink);font-weight:650;letter-spacing:-.03em}
.ring span{font-size:9px;color:var(--mut);margin-top:8px;letter-spacing:.1em}
[data-testid="stElementToolbar"]{display:none!important}
[data-testid="stDecoration"]{display:none!important}
.legend-note{font-size:11px;color:var(--mut);margin:-4px 0 8px}
.chk-hd{display:flex;align-items:center;gap:7px;font-size:10px;letter-spacing:.08em;color:var(--blue);text-transform:uppercase;margin:14px 0 6px;font-weight:600}
.chk-hd:before{content:"";width:3px;height:10px;background:var(--blue);border-radius:2px}

/* quick actions */
.quick{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:6px 0 18px}
.quick a{display:flex;flex-direction:column;min-height:104px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:15px 16px;text-decoration:none!important;transition:border-color .15s ease,box-shadow .15s ease}
.quick a:hover{border-color:#C9D2FF;box-shadow:0 6px 18px -14px rgba(77,107,254,.45)}
.quick .ql{font-size:10px;letter-spacing:.06em;color:var(--blue);font-weight:600;text-transform:uppercase}
.quick .qtitle{font-size:14px;font-weight:600;color:var(--ink);margin:8px 0 2px}
.quick p{font-size:11.5px;color:var(--mut);margin:0;line-height:1.6}
.quick .go{font-size:11px;color:#9AA1AC;margin-top:auto;padding-top:12px;display:flex;justify-content:space-between}
.quick a:hover .go{color:var(--blue)}

/* controls */
[data-testid="stForm"]{background:#FBFCFE;border:1px solid var(--line);border-radius:8px;padding:20px}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:8px;background:#fff;overflow:hidden}
[data-testid="stMultiSelect"] [data-tag]{background:var(--blue-soft)!important;border:1px solid #D5DDFF!important;border-radius:5px!important}
[data-testid="stMultiSelect"] [data-tag] span{color:var(--blue-deep)!important;font-size:12px!important}
[data-testid="stMultiSelect"] [data-tag] button svg{fill:var(--blue-deep)!important}
[data-testid="stExpander"] summary{font-size:12.5px;font-weight:500;color:var(--ink)}
.stButton>button,.stDownloadButton>button,button[kind="secondary"],button[kind="tertiary"]{border-radius:8px!important;border:1px solid #DDE1E7!important;background:#fff!important;color:var(--ink)!important;font-size:12.5px!important;font-weight:500!important;min-height:38px;box-shadow:none!important;transition:all .15s ease}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#B9C4D6!important;background:#F7F9FC!important}
button[kind="primary"],.stFormSubmitButton button[kind="primary"],button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--blue)!important;background-color:var(--blue)!important;border-color:var(--blue)!important;color:#fff!important}
button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:var(--blue-deep)!important;background-color:var(--blue-deep)!important;border-color:var(--blue-deep)!important}
[data-baseweb="input"] input,[data-baseweb="select"] div{border-radius:8px!important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px;overflow:hidden}
[data-testid="stProgress"]>div>div>div{background:var(--blue)}
[data-testid="stCaptionContainer"],.stCaption{color:var(--mut)!important;font-size:11px!important}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 16px}
[data-testid="stMetricLabel"]{font-size:10px!important;letter-spacing:.06em;color:var(--mut)!important;text-transform:uppercase}
[data-testid="stMetricValue"]{font-size:20px!important;color:var(--ink)!important;font-weight:650!important}


.mnav{display:none}

.bat-wrap{display:grid;margin-top:6px;grid-template-columns:repeat(3,1fr);gap:10px}
.batc{border:1px solid var(--line);border-radius:10px;background:#fff;padding:14px 14px 12px;box-shadow:0 1px 2px rgba(16,24,40,.03)}
.batc-h{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:600;color:var(--ink)}
.batc-h .bd{width:8px;height:8px;border-radius:2px;background:var(--green)}
.batc-h .bd.w{background:var(--amber)}.batc-h .bd.d{background:var(--red)}
.batc-h em{margin-left:auto;font-style:normal;font-size:10.5px;font-weight:600;padding:2px 7px;border-radius:4px}
.batc-h em.g{background:#ECFDF3;color:#15803D}.batc-h em.w{background:#FFF7E6;color:#B45309}.batc-h em.d{background:#FEF2F2;color:#B91C1C}
.batc-score{display:flex;align-items:baseline;gap:6px;margin:10px 0 8px}
.batc-score b{font-size:26px;line-height:1;font-weight:700;letter-spacing:-.02em;color:var(--ink)}
.batc-score span{font-size:10.5px;color:var(--mut)}
.batc-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px 10px;font-size:10.5px;color:var(--mut)}
.batc-grid b{display:block;font-size:12px;color:#2A2F38;font-weight:600;margin-top:1px}

.tblwrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:#fff;-webkit-overflow-scrolling:touch}
.tbl{width:100%;border-collapse:collapse;font-size:12px;color:var(--body)}
.tbl th{text-align:left;font-weight:600;font-size:10.5px;color:var(--mut);background:var(--sub);padding:9px 11px;border-bottom:1px solid var(--line);white-space:nowrap}
.tbl td{padding:9px 11px;border-bottom:1px solid #F1F2F5;white-space:nowrap}
.tbl td:first-child{color:var(--ink);font-weight:600}
.tbl tr:last-child td{border-bottom:0}
@media (max-width:900px){.batc-grid{margin-top:4px}}
@media (max-width:900px){.bat-wrap{grid-template-columns:1fr}}
@media (max-width:900px){
 .mnav{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:2px;overflow:visible;border-bottom:1px solid var(--line);margin:10px 0 16px;padding:0 0 8px;scroll-behavior:smooth}
 .mnav::-webkit-scrollbar{display:none}
 .mnav a{font-size:11.2px;color:#5B6472;text-decoration:none!important;padding:8px 2px;min-height:36px;border-radius:6px;white-space:nowrap;text-align:center;overflow:hidden;text-overflow:ellipsis}
 .mnav a.on{background:var(--blue-soft);color:var(--blue);font-weight:600}
 [data-testid="stDataFrame"]{overflow-x:auto!important}
 [data-testid="stDataFrame"]>div{min-width:620px}
 .snav,.snav-sec{display:none}
 .side-bottom{margin-top:4px;border-top:0;padding-top:0}
}
@media (max-width:900px){
 .block-container{padding:62px 14px 52px}
 .page-head .ph-title{font-size:21px}
 .page-head p{font-size:12.5px}
 .ph-row{flex-direction:column;gap:8px}
 .ph-tools{padding-top:0}
 .hud{grid-template-columns:repeat(2,1fr);gap:8px}
 .calc-grid{grid-template-columns:1fr}
 .hud-item{padding:11px 12px}
 .hud-item b{font-size:16px}
 .card{padding:14px 15px}
 .verdict{padding:15px 16px}
 .verdict .verdict-t{font-size:18px}
 .sec{font-size:15px;margin:24px 0 10px}
 .quick{grid-template-columns:1fr;gap:8px}
 .quick a{min-height:88px}
 .ring{width:138px;height:138px}
 .ring .in{width:100px;height:100px}
}
@media (max-width:900px){
 .ops-rail{min-height:42px;padding:7px 9px;gap:8px;margin:0 0 8px}
 .ops-brand b{font-size:10.5px}.ops-brand em{font-size:7.5px}.ops-brand .ver{display:none}
 .ops-mark{width:24px;height:24px}
 .ops-mono{display:none}
 .ops-rail{flex-wrap:nowrap;gap:6px;min-height:44px}
 .ops-brand{gap:6px}
 .ops-brand em{display:none}
 .ops-brand b{font-size:10px}
 .ops-meta{width:auto;flex:1;max-width:none;justify-content:flex-end;flex-wrap:wrap;gap:4px;padding-top:0;border-top:0}
 .ops-cycles{display:none}
 .ops-chip{font-size:8.5px;padding:4px 6px}
 .ops-switch{font-size:9px}
 .ops-alert a{margin-left:0}
 .ops-alert{font-size:11px;padding:7px 9px;gap:6px}
 .ops-alert a{margin-left:0}
 .ph-side{align-items:flex-end;width:100%}
 .head-action{justify-content:center;width:auto;min-height:36px;padding:7px 14px}
}
@media (prefers-reduced-motion:reduce){
 ::view-transition-old(root),::view-transition-new(root){animation:none!important}
 .snav a{transition:none!important}
 .mnav{scroll-behavior:auto!important}
 .ops-rail:after,.ops-mark .sweep{animation:none!important}
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


def profile_issues(p):
    """按业务优先级列出当前档案真实存在的问题；不猜天气、不编读数。"""
    meta = p.get("meta", {}) or {}
    pre = meta.get("preflight", {}) if isinstance(meta.get("preflight"), dict) else {}
    done = pre.get("done", {}) if isinstance(pre.get("done"), dict) else {}
    name = p["name"]
    url = lambda key: f"?p={key}&profile={quote(name)}"
    issues = []
    if str(meta.get("reg_status", "") or "") != "已登记" and not done.get("已完成实名登记"):
        issues.append(("warn", "登记", "档案里还没有实名登记状态，去「合规与证件」确认一下再飞。", url("compliance"), "去确认"))
    ins = str(meta.get("insurance_expire", "") or "")
    if not ins:
        issues.append(("warn", "保险", "责任险还没记录，起飞前留两分钟把有效期补进档案。", url("compliance"), "去补充"))
    else:
        try:
            ins_day = date.fromisoformat(ins)
            if ins_day < date.today():
                issues.append(("warn", "保险", f"责任险已于 {ins_day.isoformat()} 到期，续保前不要安排商业任务。", url("compliance"), "去处理"))
        except Exception:
            issues.append(("warn", "保险", "责任险到期日格式不完整，去「合规与证件」重新填一次。", url("compliance"), "去检查"))
    cycles = int(p.get("cycles", 0) or 0)
    if cycles >= 250:
        issues.append(("warn", "电池", f"电池平均 {cycles} 循环，今天航前重点查鼓包、压差和卡扣。", url("battery"), "看电池"))
    try:
        since = (date.today().month - int(p.get("last_service", 1))) % 12
        if since >= 6:
            issues.append(("warn", "保养", f"距上次保养约 {since} 个月，先查桨叶裂纹和电机异响。", url("service"), "看保养"))
    except Exception:
        pass
    if not p.get("last_preflight"):
        issues.append(("warn", "评估", "这个档案还没做过起飞评估，今天出门前先跑一次。", url("takeoff"), "开始评估"))
    return issues or [("ok", "系统", "当前待处理项已清空；飞前仍建议按清单走一遍。", url("takeoff"), "开始航前检查")]

def hero(idx, tag, title, desc, chips=()):
    chip_html = "".join(f'<span class="tag">{c}</span>' for c in chips)
    p = st.session_state.profile
    onboarded = bool(p.get("meta", {}).get("onboarded"))
    _pq = f'&profile={quote(p["name"])}' if onboarded else ""
    prof = (f'<a class="ph-profile" href="?p=profiles{_pq}" target="_self">{escape(p["name"])} · 切换</a>'
            if onboarded else '<span class="ph-profile">首次配置</span>')
    if onboarded:
        issues = profile_issues(p)
        alert = issues[0]
        issue_count = sum(1 for i in issues if i[0] == "warn")
        action_key, action_label = (("mission", "规划航线") if page_key == "takeoff"
                                    else ("insights", "看使用分析") if page_key == "debrief"
                                    else ("service", "看保养计划") if page_key == "diagnose"
                                    else ("takeoff", "开始航前检查"))
        alert_html = (f'<div class="ops-alert {alert[0]}"><span class="pulse"></span>'
                      f'<b>{alert[1]}</b><span>{escape(alert[2])}</span>'
                      f'<a href="{alert[3]}" target="_self">{alert[4]} →</a></div>')
        rail_alert = f"{issue_count} 待处理" if issue_count else "正常"
        rail = (
            '<div class="ops-rail">'
            '<div class="ops-brand"><span class="ops-mark"><svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/>'
            '<path d="M12 3v18M3 12h18" opacity=".55"/>'
            '<path class="sweep" d="M12 12L18.5 5.5" stroke="#4D6BFE" stroke-width="1.4"/>'
            '<circle cx="12" cy="12" r="1.4" fill="#4D6BFE"/></svg></span>'
            '<div><b>DRONECARE</b><em>FLIGHT OPS</em></div><span class="ver">V4.4</span></div>'
            '<div class="ops-meta">'
            f'<span class="ops-mono">{datetime.now().strftime("%m.%d · %H:%M")}</span>'
            f'<a class="ops-chip" href="?p=status{_pq}" target="_self" title="打开飞机状态"><span>UAV</span><b>{escape(p["model"])}</b></a>'
            f'<a class="ops-chip ops-cycles" href="?p=battery{_pq}" target="_self" title="打开电池台账"><span>CYCLES</span><b>{p["cycles"]}</b></a>'
            f'<a class="ops-chip ops-sys {"ok" if not issue_count else "warn"}" href="{alert[3]}" target="_self" title="{escape(alert[2])}"><span>SYS</span><b>{rail_alert}</b></a>'
            f'<a class="ops-switch" href="?p=profiles{_pq}" target="_self">切换档案</a>'
            '</div></div>'
        )
    else:
        alert_html = ""
        rail = (
            '<div class="ops-rail"><div class="ops-brand"><span class="ops-mark"><svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="12" r="9"/><path d="M12 3v18M3 12h18" opacity=".55"/></svg></span>'
            '<div><b>DRONECARE</b><em>FLIGHT OPS</em></div><span class="ver">V4.4</span></div>'
            '<div class="ops-meta"><span class="ops-mono">SETUP</span><span class="ops-chip"><span>STATE</span><b>首次配置</b></span></div></div>'
        )
        action_key, action_label = "profiles", "继续配置"
    st.markdown(rail, unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-head"><div class="crumb"><div class="l"><span>DroneCare / 工作台</span>'
        f'<b>{idx} · {tag}</b></div>{prof}</div>'
        f'<div class="ph-row"><div class="ph-main"><div class="ph-title">{title}</div><p>{desc}</p>'
        f'<div class="ph-tools">{chip_html}</div></div>'
        f'<div class="ph-side"><a class="head-action" href="?p={action_key}{_pq}" target="_self">{action_label} <span>→</span></a>'
        f'</div></div></div>',
        unsafe_allow_html=True)
    if alert_html and alert[0] != "ok":
        st.markdown(alert_html, unsafe_allow_html=True)
    if onboarded:
        mnav = ""
        for key, name, _short in PAGE_ITEMS:
            on = " on" if key == page_key else ""
            mnav += f'<a class="{on}" href="?p={key}&profile={quote(p["name"])}" target="_self">{name}</a>'
        st.markdown(f'<div class="mnav">{mnav}</div>', unsafe_allow_html=True)


def hud(items):
    inner = "".join(f'<div class="hud-item"><span>{k}</span><b>{v}</b></div>' for k, v in items)
    st.markdown(f'<div class="hud">{inner}</div>', unsafe_allow_html=True)


def calc_cards(items):
    inner = ""
    for label, value, unit, note in items:
        inner += (f'<div class="calc-card"><span>{label}</span>'
                  f'<b>{value}<i>{unit}</i></b><em>{note}</em></div>')
    st.markdown(f'<div class="calc-grid">{inner}</div>', unsafe_allow_html=True)


def verdict(kind, level, title, msg):
    st.markdown(
        f'<div class="verdict v-{kind}"><div class="lv">{level}</div><div class="verdict-t">{title}</div><p>{msg}</p></div>',
        unsafe_allow_html=True,
    )


def card(title, body):
    st.markdown(f'<div class="card"><div class="card-t">{title}</div><p>{body}</p></div>', unsafe_allow_html=True)


def tiles(items):
    out = ""
    pname = st.session_state.get("profile", {}).get("name", "")
    for no, title, body, _art, href in items:
        if pname and href.startswith("?p=") and "profile=" not in href:
            href += "&profile=" + quote(pname)
        out += (f'<a href="{href}" target="_self"><span class="ql">{no}</span>'
                f'<div class="qtitle">{title}</div><p>{body}</p><span class="go"><span>查看详情</span><span>→</span></span></a>')
    st.markdown(f'<div class="quick">{out}</div>', unsafe_allow_html=True)

PALETTE = ["#4D6BFE", "#F59E0B", "#64748B", "#DC2626", "#93B4FF", "#D97706"]


def chart(fig, height=360, legend=True):
    has_title = bool(fig.layout.title and fig.layout.title.text)
    fig.update_layout(
        height=height,
        margin=dict(l=6, r=8, t=44 if has_title else 12, b=56 if legend else 12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        font=dict(family='Inter, "PingFang SC", "Microsoft YaHei", sans-serif', color="#5A6068", size=11.5),
        title_font=dict(size=13, color="#0B0F14"),
        title=dict(x=0, xanchor="left", pad=dict(b=8)),
        hoverlabel=dict(bgcolor="#14181F", font_color="#F6F3EA", bordercolor="#14181F", font_size=11),
        bargap=0.32,
    )
    fig.update_xaxes(showline=True, linecolor="#DFDBD2", linewidth=1, ticks="", tickfont=dict(color="#7A7F87"), title_font=dict(color="#7A7F87", size=11), zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E8E4DA", gridwidth=1, showline=False, ticks="", tickfont=dict(color="#7A7F87"), title_font=dict(color="#7A7F87", size=11), zeroline=False)
    if legend:
        shown = fig.layout.showlegend if fig.layout.showlegend is not None else True
        if shown:
            fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.16, x=0,
                                          title=None, font=dict(size=11)))
        fig.update_xaxes(automargin=True)
        fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch",
                    config={"displayModeBar": False, "responsive": True})


def table(rows, min_width=620):
    if not rows:
        st.caption("暂无记录")
        return
    heads = list(rows[0].keys())
    th = "".join(f"<th>{escape(str(h))}</th>" for h in heads)
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f"<td>{escape(str(r.get(h, '—')))}</td>" for h in heads) + "</tr>"
    st.markdown(
        f'<div class="tblwrap"><table class="tbl" style="min-width:{min_width}px">'
        f'<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="sec"><span class="dot"></span>{text}</div>', unsafe_allow_html=True)


# ---------------- 数据 ----------------
@st.cache_data
def load_fuel():
    return pd.read_csv(DATA / "01_fuel.csv", encoding="utf-8-sig")


@st.cache_data
def load_risk():
    return pd.read_csv(DATA / "02_risk.csv", encoding="utf-8-sig")


@st.cache_data
def load_track():
    return pd.read_csv(DATA / "03_track.csv", encoding="utf-8-sig")


@st.cache_data
def load_fault():
    return pd.read_csv(DATA / "04_fault.csv", encoding="utf-8-sig")


# ---------------- 模型 ----------------
@st.cache_resource
def energy_model():
    """每公里能耗强度模型：载重、风速、气温、机型、天气 -> L/km"""
    df = load_fuel()
    df = df[df["飞行距离_km"] > 0].copy()
    df["强度"] = df["油耗_L"] / df["飞行距离_km"]
    X = df[["载重_kg", "风速_m_s", "气温_℃", "机型", "天气"]]
    y = df["强度"]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), ["载重_kg", "风速_m_s", "气温_℃"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["机型", "天气"]),
    ])
    pipe = Pipeline([("prep", prep), ("lr", LinearRegression())])
    pipe.fit(X, y)
    r2 = pipe.score(X, y)
    base = pipe.predict(pd.DataFrame([{
        "载重_kg": 5.0, "风速_m_s": 3.0, "气温_℃": 20.0,
        "机型": df["机型"].iloc[0], "天气": "晴"}])).mean()
    return pipe, float(r2), float(base)


@st.cache_resource
def risk_model():
    df = load_risk()
    num = ["飞行时长_min", "飞行高度_m", "飞行速度_m_s", "剩余电量_pct", "风速_m_s", "能见度_km"]
    cat = ["时段", "无人机型号", "任务类型", "空域类型"]
    X, y = df[num + cat], df["风险等级"]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    clf = Pipeline([("prep", prep), (
        "rf", RandomForestClassifier(n_estimators=300, max_depth=12,
                                     random_state=42, class_weight="balanced"))])
    clf.fit(X, y)
    return clf, float(clf.score(X, y))


@st.cache_resource
def track_model():
    df = load_track()
    feats = ["轨迹长度_km", "平均速度_m_s", "最大高度_m", "转弯次数", "悬停占比", "轨迹直线度"]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    df[feats] = df[feats].fillna(df[feats].median())
    sc = StandardScaler().fit(df[feats])
    z = sc.transform(df[feats])
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(z)
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(z)
    labels = km.predict(z)
    return df, feats, sc, km, iso, labels


@st.cache_resource
def fault_model():
    df = load_fault()
    num = ["电机温度_℃", "振动幅度_mm_s", "电池电压_V", "信号强度_dBm", "GPS精度_m"]
    cat = ["巡检环境", "机龄"]
    X, y = df[num + cat], df["故障类型"]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    clf = Pipeline([("prep", prep), (
        "rf", RandomForestClassifier(n_estimators=300, max_depth=14,
                                     random_state=42, class_weight="balanced"))])
    clf.fit(X, y)
    return clf, float(clf.score(X, y)), list(clf.classes_)


def name_patterns(df, labels, feats):
    """给 4 个簇分配互不重复的用户语言标签"""
    prof = df.assign(簇=labels).groupby("簇")[feats].mean()
    rest = list(prof.index)
    names = {}
    pick = prof.loc[rest, "悬停占比"].idxmax()
    names[pick] = ("定点悬停拍摄", "长时间原地取景，风大时耗电明显，拍摄完尽快走")
    rest.remove(pick)
    pick = prof.loc[rest, "轨迹长度_km"].idxmax()
    names[pick] = ("长距离转场", "一口气飞很远，返航电量要按 40% 以上留")
    rest.remove(pick)
    pick = prof.loc[rest, "转弯次数"].idxmax()
    names[pick] = ("近距离机动", "拐弯多、速度低，多在建筑或人群附近穿行")
    rest.remove(pick)
    if rest:
        names[rest[0]] = ("常规巡航", "平稳直线飞行，最省电的飞法")
    return prof, names


# ---------------- 建议库 ----------------
RISK_ADVICE = {
    "低风险": ("safe", "条件良好，可以按计划起飞", "当前高度、风速、能见度都在舒适区。起飞后每 5 分钟看一次电量，低于 30% 开始返航。"),
    "中风险": ("warn", "可以飞，但要收着飞", "建议把高度降到 80 m 以内、把计划时长缩短 20%，全程保持视距内，风速超过 8 m/s 立即收机。"),
    "高风险": ("warn", "不建议按原计划飞", "先降高度、减时长、换开阔场地；如果任务必须完成，改为分段作业，每段结束回场换电。"),
    "极高风险": ("stop", "现在不要起飞", "风速、电量或空域条件已经越过安全线。改期是最省钱的选择，炸机维修远高于一次改期。"),
}

FAULT_ADVICE = {
    "正常": ("safe", "各项指标正常", ["按常规航前检查执行即可", "连续 3 次自检正常可放心飞"]),
    "电机过热": ("stop", "电机过热，立即降落", ["马上降落并切断动力，不要用手直接摸电机", "冷却 20 分钟后空载试转，听是否有异响", "反复出现过热需送检修，检查轴承与电调"]),
    "电池异常": ("stop", "电池异常，停止使用", ["立即降落，远离可燃物放置", "静置 30 分钟测单节电压，压差 >0.15 V 即报废", "鼓包、异味一律不再充电"]),
    "信号丢失": ("warn", "信号链路不稳", ["检查天线朝向与遮挡，升高 10~20 m 试试", "关闭附近 2.4G 干扰源（路由器、图传中继）", "频繁丢图传需检查馈线接头"]),
    "GPS 漂移": ("warn", "定位精度下降", ["等 2 分钟让星历收敛，HDOP 降到 1.5 以下再飞", "远离金属屋面与高压线", "校准指南针后再起飞"]),
}
FAULT_COST = {"正常": "0 元", "电机过热": "280 ~ 600 元", "电池异常": "400 ~ 900 元",
              "信号丢失": "0 ~ 150 元（多为排查）", "GPS 漂移": "0 ~ 150 元（校准为主）"}
FAULT_URGENT = {"正常": "无需处理", "电机过热": "高", "电池异常": "高",
                "信号丢失": "中", "GPS 漂移": "低"}


# ---------------- 档案 ----------------
BASE_PROFILE = dict(model="多旋翼", capacity=5000, endurance=34, cruise=12.0,
                    buy_year=2024, cycles=87, hours=126, last_service=9)
DEFAULT_BATTERIES = [
    dict(no="A1", cycles=87, diff=0.03, look="正常"),
    dict(no="A2", cycles=142, diff=0.06, look="正常"),
    dict(no="B1", cycles=233, diff=0.12, look="轻微鼓包"),
]
MODELS = ["多旋翼", "固定翼", "直升机"]


def model_options(current):
    """兼容旧档案里直接写具体机型名的情况，避免 selectbox index 崩掉。"""
    return MODELS if current in MODELS else [current] + MODELS


WIND_LIMIT_OFFICIAL = {"DJI Mavic 3": 12.0, "DJI Mini 4 Pro": 10.7, "DJI Mini 3": 10.7}


def wind_limit_info(p):
    """机型抗风上限与口径：能匹配到官方机型就用官方值，否则用通用保守值。"""
    m = str(p.get("model", ""))
    for key, val in WIND_LIMIT_OFFICIAL.items():
        if key in m:
            return val, f"{key} DJI 官方参数"
    return 10.0, "通用多旋翼 10.0 m/s 保守规划值；具体机型可在「我的档案」改成官方型号"



def make_profile(name, **kw):
    d = dict(BASE_PROFILE)
    d.update({k: v for k, v in kw.items() if k in BASE_PROFILE})
    d["name"] = name
    d["note"] = kw.get("note", "")
    d["batteries"] = ([dict(b) for b in kw["batteries"]] if kw.get("batteries")
                      else [dict(no="A1", cycles=int(d["cycles"]), diff=0.03, look="正常")])
    d["last_preflight"] = None
    d["checks"] = list(kw.get("checks") or [])
    d["custom"] = list(kw.get("custom") or [])
    d["meta"] = dict(kw.get("meta") or {})
    return d


DB = DB()


def battery_score(b):
    """单块电池健康分：循环 55% + 压差 25% + 外观 20%，全站共用。"""
    s_cycle = max(0, 100 - int(b.get("cycles", 0)) / 400 * 100)
    s_diff = 100 if float(b.get("diff", 0)) <= 0.1 else (60 if float(b.get("diff", 0)) <= 0.15 else 10)
    s_look = {"正常": 100, "轻微鼓包": 40, "鼓包/漏液": 0}.get(b.get("look", "正常"), 40)
    return round(s_cycle * 0.55 + s_diff * 0.25 + s_look * 0.2)


def fleet_cycles(p):
    """档案级循环取电池台账的平均值，避免档案页与电池页各说各话。"""
    bats = p.get("batteries") or []
    if bats:
        vals = [max(0, int(b.get("cycles", 0))) for b in bats]
        return max(0, round(sum(vals) / len(vals)))
    return max(0, int(p.get("cycles", 0)))


def sync_profile(p):
    """把当前档案写回数据库；循环数始终由电池台账推导。"""
    p["cycles"] = fleet_cycles(p)
    DB.save_profile(p)


if "profiles" not in st.session_state:
    loaded = DB.load_profiles()
    if loaded:
        st.session_state.profiles = loaded
    else:
        st.session_state.profiles = {"我的无人机": make_profile("我的无人机")}
        sync_profile(st.session_state.profiles["我的无人机"])
for _p in st.session_state.profiles.values():
    if _p.get("batteries"):
        _p["cycles"] = fleet_cycles(_p)
if "active" not in st.session_state or st.session_state.active not in st.session_state.profiles:
    st.session_state.active = list(st.session_state.profiles)[0]
st.session_state.profile = st.session_state.profiles[st.session_state.active]


def next_profile_name(prefix="新档案"):
    n, i = prefix, 2
    while n in st.session_state.profiles:
        n = f"{prefix} {i}"
        i += 1
    return n


CHECK_LIB = {
    "机身与结构": ["机臂无裂纹、螺丝紧固", "桨叶无裂纹、无缺角", "机身无进水、无形变", "起落架与脚架完好"],
    "动力与电池": ["电池卡扣锁紧、无鼓包", "电池电压正常、压差 ≤0.1 V", "电机转动顺畅、无异响", "桨叶安装方向正确"],
    "链路与导航": ["遥控与图传信号正常", "GPS 星数 ≥12、HDOP ≤1.5", "返航点已刷新", "指南针已校准"],
    "环境与场地": ["起降点平整、周边无人", "净空无高压线、无高大障碍", "风速在机型抗风上限内", "能见度满足目视飞行"],
    "法规与任务": ["已完成实名登记", "空域已确认或已报备", "航线无禁飞区、无临时管制", "责任保险在有效期"],
}
ALL_ITEMS = [i for g in CHECK_LIB.values() for i in g]

TASK_EXTRAS = {
    "航拍": ["云台卡扣锁紧、镜头洁净", "存储卡剩余 ≥32G 且已格式化", "按光线装好 ND 滤镜"],
    "巡检": ["避障与感知镜头洁净", "航线附近无强电磁干扰源", "图传与电量满足往返"],
    "测绘": ["RTK 基站或网络 RTK 已固定", "航线高度与重叠率已复核", "相机曝光与参数已锁定"],
}

# ---------------- 侧边导航 ----------------
PAGE_ITEMS = [
    ("status", "飞机状态", "状态"),
    ("takeoff", "起飞决策", "起飞"),
    ("mission", "任务规划", "任务"),
    ("debrief", "飞行复盘", "复盘"),
    ("diagnose", "故障自检", "自检"),
    ("battery", "电池台账", "电池"),
    ("service", "保养计划", "保养"),
    ("profiles", "我的档案", "档案"),
    ("insights", "使用分析", "分析"),
    ("compliance", "合规与证件", "合规"),
]
PAGE_BY_KEY = {k: name for k, name, _ in PAGE_ITEMS}
PAGE_BY_NAME = {name: k for k, name, _ in PAGE_ITEMS}

raw_key = st.query_params.get("p", "status")
if isinstance(raw_key, list):
    raw_key = raw_key[0] if raw_key else "status"
page_key = raw_key if raw_key in PAGE_BY_KEY else "status"
page = PAGE_BY_KEY[page_key]

prof_param = st.query_params.get("profile")
# URL 里的 profile 只在“第一次带到这个档案”时生效。
# 否则用户从侧栏切到 B 档案后，rerun 仍会被地址里的 A 档案覆盖。
if (prof_param and prof_param in st.session_state.profiles
        and st.session_state.get("_url_profile_applied") != prof_param):
    st.session_state.active = prof_param
    st.session_state["_url_profile_applied"] = prof_param
st.session_state.profile = st.session_state.profiles[st.session_state.active]

ICONS = {
 "status": '<circle cx="8" cy="8" r="5.2"/><path d="M8 4.6v3.6l2.4 1.4"/>',
 "takeoff": '<path d="M8 13V3.5M4.6 6.9L8 3.5l3.4 3.4"/><path d="M3 13.5h10"/>',
 "mission": '<rect x="2.5" y="2.5" width="4.6" height="4.6"/><rect x="8.9" y="2.5" width="4.6" height="4.6"/><rect x="2.5" y="8.9" width="4.6" height="4.6"/><rect x="8.9" y="8.9" width="4.6" height="4.6"/>',
 "debrief": '<path d="M2.5 13.5h11M4 11l2.6-3 2.2 1.8L13 4.5"/>',
 "diagnose": '<circle cx="8" cy="8" r="5.4"/><path d="M5.6 10.4l4.8-4.8M9.4 5.6l1 1M5.6 9.4l1 1"/>',
 "battery": '<rect x="2.5" y="5" width="9.5" height="6.2" rx="1.2"/><path d="M12 7.2h1.5v2h-1.5M6.6 6.8L5.4 8.5h2.2L6.4 10"/>',
 "service": '<rect x="2.8" y="3.8" width="10.4" height="9.4" rx="1.2"/><path d="M3 6.6h10M5.5 2.4v2.6M10.5 2.4v2.6"/>',
 "profiles": '<circle cx="8" cy="5.4" r="2.4"/><path d="M3.5 13c.5-2.5 2.3-3.8 4.5-3.8s4 1.3 4.5 3.8"/>',
 "insights": '<path d="M3 13V9M8 13V5M13 13V7"/>',
 "compliance": '<path d="M8 2.2l4.6 1.8v4c0 2.8-2 4.6-4.6 5.8-2.6-1.2-4.6-3-4.6-5.8V4z"/><path d="M5.8 8.2l1.5 1.5 3-3"/>',
}
def nav_svg(key):
    return f'<svg viewBox="0 0 16 16" aria-hidden="true">{ICONS.get(key, "")}</svg>'

p = st.session_state.profile
onboarded = bool(p.get("meta", {}).get("onboarded"))
with st.sidebar:
    st.markdown(
        '<div class="sbrand"><span class="mark">'
        '<svg viewBox="0 0 24 24" fill="none">'
        '<circle cx="12" cy="12" r="2.6" stroke="rgba(255,255,255,.95)" stroke-width="1.2"/>'
        '<circle cx="4.5" cy="4.5" r="1.6" stroke="rgba(255,255,255,.75)" stroke-width="1"/>'
        '<circle cx="19.5" cy="4.5" r="1.6" stroke="rgba(255,255,255,.75)" stroke-width="1"/>'
        '<circle cx="4.5" cy="19.5" r="1.6" stroke="rgba(255,255,255,.75)" stroke-width="1"/>'
        '<circle cx="19.5" cy="19.5" r="1.6" stroke="rgba(255,255,255,.75)" stroke-width="1"/>'
        '<path d="M6 6l4.2 4.2M18 6l-4.2 4.2M6 18l4.2-4.2M18 18l-4.2-4.2" stroke="rgba(255,255,255,.45)" stroke-width="1"/>'
        '</svg></span><div><b>DroneCare</b><small>无人机使用管家</small></div></div>',
        unsafe_allow_html=True)
    if onboarded:
        st.markdown('<div class="snav-sec">工作台</div>', unsafe_allow_html=True)
        nav = ""
        for key, name, short in PAGE_ITEMS:
            on = " on" if key == page_key else ""
            nav += f'<a class="{on}" href="?p={key}&profile={quote(p["name"])}" target="_self">{nav_svg(key)}<span>{name}</span></a>'
        st.markdown(f'<div class="snav">{nav}</div>', unsafe_allow_html=True)
        st.markdown('<div class="side-bottom"><div class="side-label">当前档案</div>', unsafe_allow_html=True)
        names = list(st.session_state.profiles)
        idx = names.index(st.session_state.active) if st.session_state.active in names else 0
        sel = st.selectbox("当前档案", names, index=idx, label_visibility="collapsed",
                        key=f"profile_sel_{st.session_state.active}")
        if sel != st.session_state.active:
            st.session_state.active = sel
            st.query_params.update({"profile": sel})
            st.session_state["_url_profile_applied"] = sel
            st.rerun()
        p = st.session_state.profile
        bat_left = max(0, 100 - p["cycles"] / 400 * 100)
        last = p.get("last_preflight")
        last_txt = f'上次评估 {last["level"]} · {last["time"]}' if last else "还没做过起飞评估"
        st.markdown(
            f'<div class="side-prof"><div class="nm">{p["name"]}</div>'
            f'<div class="mt">{p["model"]} · {p["endurance"]} min · 平均 {p["cycles"]} 循环</div>'
            f'<div class="side-bar"><span style="width:{bat_left:.0f}%"></span></div>'
            f'<div class="mt">{last_txt}</div></div>'
            f'<div class="side-note">数据存本机，重开浏览器不会丢。<br>自动保存 · 本地数据库 · V4.4</div>',
            unsafe_allow_html=True)
    else:
        st.markdown('<div class="side-note" style="margin-top:18px">完成首次配置后，这里会出现 10 个功能入口。</div>',
                    unsafe_allow_html=True)
p = st.session_state.profile

# ================= 1. 我的飞机 =================
# ---------------- 首次使用引导 ----------------
if not st.session_state.profile.get("meta", {}).get("onboarded"):
    hero("00", "SETUP", "建立飞机档案",
         "后面所有判断都按这架飞机算。只要填一次，之后在「我的档案」里随时能改。",
         ["一次填完", "可跳过", "随时修改"])
    with st.form("onboard_form"):
        o1, o2 = st.columns(2)
        scene = o1.selectbox("主要拿它做什么", ["航拍创作", "巡检/作业", "测绘", "学习练习", "其他"])
        exp = o2.selectbox("飞行经验", ["刚上手", "飞过一阵", "老手"])
        o3, o4 = st.columns(2)
        home_area = o3.text_input("常飞区域", placeholder="如：浑河沿岸、公司屋顶")
        reg_status = o4.selectbox("实名登记", ["已登记", "还没登记", "不确定"])
        o5, o6 = st.columns(2)
        reg_no = o5.text_input("登记编号（没有可留空）", placeholder="UOM 生成的登记号")
        has_ins = o6.checkbox("已买责任险", value=False)
        ins = o6.date_input("保险到期", value=date.today() + timedelta(days=365),
                            disabled=not has_ins)
        st.caption("这些信息只存在本地数据库，用来做到期提醒和检查清单，不会上传到第三方。")
        if st.form_submit_button("保存并开始使用", width="stretch", type="primary"):
            meta = dict(st.session_state.profile.get("meta", {}))
            meta.update(scene=scene, experience=exp, home_area=home_area,
                        reg_status=reg_status, reg_no=reg_no,
                        insurance_expire=ins.isoformat() if has_ins else "",
                        onboarded=True)
            st.session_state.profile["meta"] = meta
            extra = TASK_EXTRAS.get(scene, [])
            st.session_state.profile["checks"] = list(dict.fromkeys([i for g in CHECK_LIB.values() for i in g[:3]] + extra))
            st.session_state.profile["custom"] = list(dict.fromkeys(extra))
            sync_profile(st.session_state.profile)
            st.rerun()
    if st.button("先跳过，直接进入", width="content"):
        meta = dict(st.session_state.profile.get("meta", {}))
        meta["onboarded"] = True
        st.session_state.profile["meta"] = meta
        sync_profile(st.session_state.profile)
        st.rerun()
    st.stop()

if page == "飞机状态":
    hero("01", "DEVICE STATUS", "飞机状态",
         "综合健康分、电池剩余寿命、上次评估和下一步动作，全部按当前档案实时计算。",
         ["健康分", "剩余寿命", "下一步"])

    p = st.session_state.profile
    _bats = p.get("batteries") or []
    health_battery = (round(sum(battery_score(b) for b in _bats) / len(_bats))
                      if _bats else max(0, min(100, 100 - p["cycles"] / 400 * 100)))
    age = max(0, date.today().year - p["buy_year"])
    health_age = max(10, 100 - age * 12)
    health_hours = max(0, min(100, 100 - p["hours"] / 600 * 100))
    since_service = (date.today().month - p["last_service"]) % 12
    health_service = max(10, 100 - since_service * 10)
    health = round(health_battery * 0.42 + health_age * 0.2 + health_hours * 0.2 + health_service * 0.18)

    c1, c2 = st.columns([1, 1.618], gap="large")
    with c1:
        st.markdown(
            f'<div class="ring" style="--p:{health}"><div class="in">'
            f'<b>{health}</b><span>HEALTH / 100</span></div></div>',
            unsafe_allow_html=True)
        st.caption("电池按循环/压差/外观加权后取全队平均；四项再加权，低于 60 建议做一次全面检查。")
    with c2:
        parts = pd.DataFrame({
            "维度": ["电池", "机龄", "使用强度", "保养", "综合"],
            "得分": [health_battery, health_age, health_hours, health_service, health]})
        colors = ["#F59E0B" if d == "综合" else "#93B4FF" for d in parts["维度"]]
        bar = go.Figure(go.Bar(x=parts["得分"], y=parts["维度"], orientation="h",
                               marker_color=colors,
                               text=[f"{v:.0f}" for v in parts["得分"]], textposition="outside"))
        bar.update_layout(title="健康分构成", yaxis_title="", xaxis_range=[0, 112])
        chart(bar, 300)

    hud([("HEALTH", f"{health}/100"), ("AVG CYCLES", f'{p["cycles"]} 次'),
         ("AGE", f"{age} 年"), ("HOURS", f'{p["hours"]} h')])

    meta_h = p.get("meta", {})
    worst_b = max(p.get("batteries", []), key=lambda b: b["cycles"]) if p.get("batteries") else None
    ins_txt = "未填写"
    if meta_h.get("insurance_expire"):
        try:
            dd = (date.fromisoformat(meta_h["insurance_expire"]) - date.today()).days
            ins_txt = f"剩余 {dd} 天" if dd >= 0 else "已过期"
        except Exception:
            ins_txt = "日期有误"
    section("飞行前先看三件事")
    tiles([
        ("01 / COMPLIANCE", "合规状态", f'登记：{meta_h.get("reg_status") or "未填写"}｜保险：{ins_txt}', "bg-city", "?p=compliance"),
        ("02 / BATTERY", "电池余量", f'循环最高的是 {worst_b["no"]}，{worst_b["cycles"]} 次，健康分需重点关注。' if worst_b else "还没登记电池。", "bg-core", "?p=battery"),
        ("03 / LAST CHECK", "上次评估", f'{p["last_preflight"]["time"]} · {p["last_preflight"]["level"]}' if p.get("last_preflight") else "还没做过，出门前先跑一次。", "bg-radar", "?p=takeoff"),
    ])

    if p.get("last_preflight"):
        lp = p["last_preflight"]
        kind = {"低风险": "safe", "中风险": "warn", "高风险": "warn", "极高风险": "stop",
                "GO": "safe", "CAUTION": "warn", "NO": "stop", "HOLD": "warn"}.get(lp["level"], "warn")
        verdict(kind, f'LAST CHECK · {lp["time"]}', f'上次起飞评估：{lp["level"]}',
                f'{lp["mission"]}｜风速 {lp["wind"]} m/s｜能见度 {lp["vis"]} km。{lp["advice"]}')
    else:
        card("还没做过起飞评估", "去「起飞决策」填一次当天条件，结论会留在这里，下次打开就能看到上次的判断。")

    section("下一步做什么")
    tips = []
    if p["cycles"] >= 200:
        tips.append(("电池进入中后段", f'电池台账平均循环 {p["cycles"]} 次，已超过 400 次官方更换红线的一半。建议本月做一次满充满放校准，并开始留意新电池价格。'))
    else:
        tips.append(("电池状态良好", f'电池台账平均循环 {p["cycles"]} 次，按每周 2 次估算还能用约 {(400 - p["cycles"]) // 2} 周。避免满电长期存放。'))
    if (date.today().month - p["last_service"]) % 12 >= 4:
        tips.append(("该做一次保养了", f'距上次保养约 {(date.today().month - p["last_service"]) % 12} 个月。重点检查桨叶裂纹、电机轴承、机身螺丝。'))
    if p["hours"] >= 100:
        tips.append(("累计飞行已过 100 小时", "建议检查桨叶更换周期与机臂结构件，超过 100 小时的老化多为隐性裂纹。"))
    for t, b in tips:
        card(t, b)

    with st.expander("术语与口径"):
        st.markdown(
            "- **真高**：飞机到其正下方地面的实时垂直距离，楼顶起飞按楼顶算，不是海拔。\n"
            "- **循环次数**：完整充放电一次算 1 次，部分充电按累计电量折算。厂商通常以 400 次为更换红线。\n"
            "- **压差**：同一电池各电芯静置电压的最大差值，0.1 V 以内正常。\n"
            "- **GSD**：地面采样距离，指照片一个像素对应地面多少厘米，越小越清晰。\n"
            "- **安全单程**：按当前电量与负载算出、并预留 45% 返航余量后，能飞出的单程距离。")

    with st.expander("修改设备信息"):
        with st.form("profile_form"):
            f1, f2, f3 = st.columns(3)
            _mo = model_options(p["model"])
            model = f1.selectbox("机型", _mo, index=_mo.index(p["model"]))
            capacity = f2.number_input("电池容量 mAh", 1000, 30000, max(1000, min(30000, int(p["capacity"]))), 500)
            endurance = f3.number_input("官方续航 min", 5, 90, p["endurance"])
            f4, f5, f6 = st.columns(3)
            cruise = f4.number_input("巡航速度 m/s", 2.0, 30.0, p["cruise"], 0.5)
            buy_year = f5.number_input("购入年份", 2015, 2026, p["buy_year"])
            cycles = f6.number_input("平均循环（电池台账自动同步）", 0, 500, p["cycles"], disabled=True)
            f7, f8, _ = st.columns(3)
            hours = f7.number_input("累计飞行小时", 0, 2000, p["hours"])
            last_service = f8.number_input("上次保养月份", 1, 12, p["last_service"])
            if st.form_submit_button("保存", width="stretch"):
                p.update(model=model, capacity=int(capacity), endurance=int(endurance),
                         cruise=float(cruise), buy_year=int(buy_year), cycles=int(cycles),
                         hours=int(hours), last_service=int(last_service))
                sync_profile(p)
                st.rerun()

# ================= 2. 能不能飞 =================
elif page == "起飞决策":
    _ck_notice = st.session_state.pop("_ck_notice", None)
    if _ck_notice:
        st.toast(_ck_notice, icon="✅" if _ck_notice.startswith("已确认") else "↩️")
    hero("02", "评估", "起飞决策",
         "填当天风、能见度、电量和任务，系统先算够不够飞完，再给能飞、谨慎、别飞的结论和调整办法。",
         ["续航", "风险", "检查清单"])

    p = st.session_state.profile
    left, right = st.columns([1.618, 1], gap="large")

    with left:
        section("本次任务")
        a, b, c = st.columns(3)
        mission = a.selectbox("任务类型", ["航拍", "巡检", "测绘", "植保", "物流配送"])
        airspace = b.selectbox("空域性质", ["开放空域", "报备空域", "管控空域"])
        period = c.selectbox("时段", ["清晨", "上午", "中午", "下午", "傍晚", "夜间"])
        d, e, f = st.columns(3)
        dur = d.slider("计划飞行时长 min", 5, 90, 25, help="从起飞到落地的总时间，含悬停和返航；不确定就按任务最坏情况填。")
        height = e.slider("计划飞行高度 m", 10, 400, 80, help="填相对地面的真高；楼顶起飞按楼顶到飞机的垂直距离算，不是海拔。")
        load = f.slider("挂载重量 kg", 0, 20, 2, help="含相机、云台、保护罩、挂载件在内的全部起飞重量。")
        g, h, i = st.columns(3)
        wind = g.slider("风速 m/s", 0.0, 15.0, 4.0, 0.5, help="用当地气象的 10 分钟平均风速，不要填阵风峰值；阵风会让实际风险更高。")
        vis = h.slider("能见度 km", 0.2, 20.0, 8.0, 0.2, help="以能看清起降点和返航方向为准；雾、霾、逆光都要按实际目视距离下调。")
        battery = i.slider("起飞前电量 %", 10, 100, 85, help="起飞前静置 5 分钟后读 App 电量，不要用刚充完还很热的电池读数。")
        wind_cap, wind_src = wind_limit_info(p)
        st.caption(f"这架飞机的抗风上限：{wind_cap:.1f} m/s（{wind_src}；超过此值按极限风险处理）。")

        with st.expander("航前检查清单（自选项目 · 整行可点）", expanded=True):
            quick = ["桨叶无裂纹、无缺角", "电池卡扣锁紧、无鼓包", "返航点已刷新",
                     "净空无高压线、无高大障碍", "已完成实名登记", "能见度满足目视飞行",
                     "风速在机型抗风上限内", "GPS 星数 ≥12、HDOP ≤1.5"]
            default_items = (p.get("checks") or quick) + [c for c in p.get("custom", [])
                                                          if c not in (p.get("checks") or [])]
            all_items = ALL_ITEMS + [c for c in p.get("custom", []) if c not in ALL_ITEMS]
            ver = st.session_state.get("check_ver", 0)

            b1, b2, b3 = st.columns([1, 1, 1])
            if b1.button("快速 8 项", width="stretch"):
                p["checks"] = quick
                sync_profile(p)
                st.session_state.check_ver = ver + 1
                st.rerun()
            if b2.button("标准 15 项", width="stretch"):
                p["checks"] = [i for g in CHECK_LIB.values() for i in g[:3]]
                sync_profile(p)
                st.session_state.check_ver = ver + 1
                st.rerun()
            if b3.button("全部 20 项", width="stretch"):
                p["checks"] = list(ALL_ITEMS)
                sync_profile(p)
                st.session_state.check_ver = ver + 1
                st.rerun()

            picked = st.multiselect(
                "本次要检查哪些项（可增可减，点右侧 × 移除）", all_items,
                default=[x for x in default_items if x in all_items],
                key=f"pick_{ver}", placeholder="选择检查项，或用上方预设")
            if picked != p.get("checks"):
                p["checks"] = list(picked)
                sync_profile(p)
            p.setdefault("meta", {})
            pf_meta = p["meta"].get("preflight")
            if not isinstance(pf_meta, dict):
                pf_meta = {}
                p["meta"]["preflight"] = pf_meta
            try:
                _last_check = datetime.fromisoformat(str(pf_meta.get("ts", "")))
                _expired = datetime.now() - _last_check > timedelta(hours=12)
            except Exception:
                _expired = True
            if _expired:
                pf_meta["done"] = {}
                pf_meta["ts"] = ""
            check_state = pf_meta.setdefault("done", {})
            widget_ver = st.session_state.setdefault("chk_ui_ver", 0)
            prefix = f"ckui_{p['name']}_"

            progress_slot = st.empty()
            st.caption("点击整行或方框即可勾选/取消；勾选 = 已完成，进度和结论立即重算。状态按档案保存 12 小时，切页/刷新不丢，超时自动重置。")
            b_ok, b_reset = st.columns([1, 1])
            with b_ok:
                if st.button("一键全部确认", width="stretch") and picked:
                    for i in picked:
                        check_state[i] = True
                    pf_meta["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    sync_profile(p)
                    st.session_state["_ck_notice"] = f"已确认全部 {len(picked)} 项"
                    st.session_state["chk_ui_ver"] = widget_ver + 1
                    st.rerun()
            with b_reset:
                if st.button("全部重置", width="stretch") and picked:
                    for i in picked:
                        check_state[i] = False
                    pf_meta["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    sync_profile(p)
                    st.session_state["_ck_notice"] = "已全部重置，重新开始航前检查"
                    st.session_state["chk_ui_ver"] = widget_ver + 1
                    st.rerun()

            for group, items in CHECK_LIB.items():
                sel = [i for i in picked if i in items]
                if sel:
                    st.markdown(f'<div class="chk-hd">{group}</div>', unsafe_allow_html=True)
                    for item in sel:
                        checked = bool(check_state.get(item, False))
                        if st.button(item,
                                     key=f"ckbtn_{'on' if checked else 'off'}_{prefix}{widget_ver}_{item}",
                                     width="stretch", type="tertiary"):
                            check_state[item] = not checked
                            pf_meta["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            p.setdefault("meta", {})["preflight"] = pf_meta
                            sync_profile(p)
                            st.session_state["_ck_notice"] = ("已确认：" if not checked else "已取消：") + item
                            st.session_state["chk_ui_ver"] = widget_ver + 1
                            st.rerun()

            custom_sel = [i for i in picked if i not in ALL_ITEMS]
            if custom_sel:
                st.markdown('<div class="chk-hd">我的自定义项</div>', unsafe_allow_html=True)
                for item in custom_sel:
                    checked = bool(check_state.get(item, False))
                    if st.button(item,
                                 key=f"ckbtn_{'on' if checked else 'off'}_{prefix}{widget_ver}_{item}",
                                 width="stretch", type="tertiary"):
                        check_state[item] = not checked
                        pf_meta["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        p.setdefault("meta", {})["preflight"] = pf_meta
                        sync_profile(p)
                        st.session_state["_ck_notice"] = ("已确认：" if not checked else "已取消：") + item
                        st.session_state["chk_ui_ver"] = widget_ver + 1
                        st.rerun()

            done = sum(bool(check_state.get(i, False)) for i in picked)
            miss = len(picked) - done
            pass_rate = done / len(picked) if picked else 0
            if picked:
                progress_slot.progress(pass_rate, text=f"已确认 {done} / {len(picked)} 项" +
                                       (f"，还有 {miss} 项未确认" if miss else "，全部通过"))
            else:
                progress_slot.progress(0, text="尚未选择检查项")
            with st.expander("增删本次检查项"):
                if st.button(f"按「{mission}」任务补 3 项", width="content"):
                    extra = TASK_EXTRAS.get(mission, [])
                    if extra:
                        p["custom"] = list(dict.fromkeys(list(p.get("custom", [])) + extra))
                        p["checks"] = list(dict.fromkeys(picked + extra))
                        sync_profile(p)
                        st.session_state.check_ver = ver + 1
                        st.rerun()
                with st.form("add_check_form", clear_on_submit=True):
                    fa, fb = st.columns([3, 1])
                    new_item = fa.text_input("添加自己的检查项", placeholder="例如：机腹下视避障镜头已擦净",
                                             label_visibility="collapsed")
                    if fb.form_submit_button("加入清单", width="stretch") and new_item.strip():
                        item = new_item.strip()
                        if item not in p.get("custom", []):
                            p["custom"] = list(p.get("custom", [])) + [item]
                        p["checks"] = list(dict.fromkeys(picked + [item]))
                        sync_profile(p)
                        st.session_state.check_ver = ver + 1
                        st.rerun()
                if st.button("保存为我的默认清单", width="content"):
                    p["checks"] = list(picked)
                    sync_profile(p)
                    st.success("已保存，下次打开还是这套清单")

            if len(picked) < 6:
                st.caption("清单少于 6 项，覆盖不全，结论会按「检查不足」处理。")

    # 续航估算
    pipe, r2, _ = energy_model()
    def intensity(load_kg, wind_ms, temp=20.0):
        return float(pipe.predict(pd.DataFrame([{
            "载重_kg": load_kg, "风速_m_s": wind_ms, "气温_℃": temp,
            "机型": p["model"], "天气": "晴"}])).mean())

    base_i = intensity(5.0, 3.0)
    cur_i = intensity(load, wind)
    ratio = max(0.5, min(2.5, cur_i / base_i))
    est_endurance = max(4, p["endurance"] * (1 / ratio))
    safe_range = est_endurance / 60 * p["cruise"] * 0.55
    usable_min = est_endurance * (battery / 100) * 0.8

    risk_clf, risk_acc = risk_model()
    risk_row = pd.DataFrame([{
        "飞行时长_min": dur, "飞行高度_m": height, "飞行速度_m_s": p["cruise"],
        "剩余电量_pct": battery, "风速_m_s": wind, "能见度_km": vis,
        "时段": period, "无人机型号": p["model"], "任务类型": mission,
        "空域类型": airspace}])
    proba = risk_clf.predict_proba(risk_row)[0]
    classes = list(risk_clf.classes_)
    rank = ["低风险", "中风险", "高风险", "极高风险"]
    prob_map = {c: float(pr) for c, pr in zip(classes, proba)}
    level = max(prob_map, key=prob_map.get)
    model_level = level

    # 硬性红线覆盖模型判断
    hard_stop = airspace == "管控空域" or wind >= wind_cap or battery <= 25 or vis <= 1.0
    if dur > usable_min and rank.index(level) < 1:
        level = "中风险"
    if dur > usable_min * 1.4 and rank.index(level) < 2:
        level = "高风险"
    if not picked:
        level = "高风险"
    elif len(picked) < 6 and rank.index(level) < 1:
        level = "中风险"
    elif pass_rate < 0.75 and rank.index(level) < 2:
        level = "高风险"
    elif miss > 0 and rank.index(level) < 1:
        # 还有未确认项，至少不能给“低风险”；全部逐项确认后才回到低风险。
        level = "中风险"
    if hard_stop:
        level = "极高风险"

    meta_now = p.get("meta", {})
    comp_issues = []
    if meta_now.get("reg_status") == "还没登记":
        comp_issues.append("实名登记还没完成")
    ins_raw = meta_now.get("insurance_expire", "")
    try:
        ins_day = date.fromisoformat(ins_raw)
        if (ins_day - date.today()).days < 0:
            comp_issues.append(f"责任险已于 {ins_day.isoformat()} 到期")
    except Exception:
        pass
    if comp_issues and rank.index(level) < 2:
        level = "高风险"

    with right:
        section("结论")
        kind, title, msg = RISK_ADVICE[level]
        reasons = []
        if wind >= wind_cap * 0.75:
            reasons.append(f"风速 {wind} m/s 已达到这架飞机抗风上限（{wind_cap:.1f} m/s）的 75%")
        if battery <= 35:
            reasons.append(f"起飞电量只有 {battery}%，扣掉返航余量后可用时间很短")
        if airspace == "管控空域":
            reasons.append("管控空域要提前报备，没报备就起飞属于违规")
        if height > 120:
            reasons.append(f"计划高度 {height} m 超过 120 m 限高")
        if vis <= 3:
            reasons.append(f"能见度 {vis} km，目视很难判断距离")
        if dur > usable_min:
            reasons.append(f"计划飞 {dur} 分钟，但按当前电量只够 {round(usable_min)} 分钟")
        if not picked:
            reasons.append("检查清单为空，至少保留 6 项才能做航前确认")
        elif len(picked) < 6:
            reasons.append(f"检查项只有 {len(picked)} 项，覆盖不全")
        elif pass_rate < 1:
            reasons.append(f"航前检查还有 {miss} 项没确认")
        reasons.extend(comp_issues)
        if not reasons:
            reasons.append("各项条件都在安全范围内")
        note = ""
        if model_level != level:
            note = f"（模型原本判为{model_level}，已按电量、时长、空域与检查完成度上调）"
        verdict(kind, level.upper(), title, msg + " 判断依据：" + "；".join(reasons) + "。" + note)
        if st.button("把这次评估记入档案", width="content"):
            p["last_preflight"] = dict(
                level=level, time=date.today().strftime("%m-%d"), mission=mission,
                wind=wind, vis=vis, advice=title)
            DB.add_preflight(p["name"], level, mission, wind, vis, height, battery, dur, title)
            st.success("已记录。档案首页的“上次评估”和「使用分析」已同步更新。")

        calc_cards([
            ("预计续航", f"{est_endurance:.0f}", "min", f"↑ 负载系数 {ratio:.2f}"),
            ("安全单程", f"{safe_range:.1f}", "km", f"↑ 往返约 {safe_range * 2:.1f} km"),
            ("可用时间", f"{usable_min:.0f}", "min", f"↑ 按 {battery}% 电量计算"),
        ])
        st.caption("以上为本次输入的测算结果；点“把这次评估记入档案”后，飞机状态与使用分析才会同步更新。"
                   "参数依据：DJI 官方续航/抗风参数、CAAC 120 m 空域规定、DJI 400 次电池更换红线；页底「数据依据与公开来源」可查看原文。")

    section("风险构成")
    c1, c2 = st.columns([1.618, 1], gap="large")
    with c1:
        vals = [prob_map.get(k, 0) for k in rank]
        bar = go.Figure(go.Bar(
            x=rank, y=vals,
            marker_color=["#4D6BFE", "#F59E0B", "#DC2626", "#DC2626"],
            text=[f"{v:.0%}" for v in vals], textposition="outside"))
        bar.update_layout(title="模型给出的四档概率", showlegend=False,
                          yaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
        chart(bar, 320)
        st.caption("模型概率只反映历史数据规律；上方结论已叠加电量、时长、空域与检查清单的红线。")
    with c2:
        card("怎么把风险降下来",
             f"续航不够 → 减载重 1 kg，或把时长压到 {min(dur, round(usable_min))} 分钟；"
             f"风太大 → 改到清晨（通常风速最低）；空域受限 → 先报备再飞；"
             f"电量不足 → 回场换电，别赌返航。")

    section("法规与安全底线")
    r1, r2, r3 = st.columns(3)
    with r1:
        card("实名与标识", "《无人驾驶航空器飞行管理暂行条例》第十条：所有者应实名登记。到 uas.caac.gov.cn 登记，二维码贴机身；未登记可罚 200 元，情节严重 2000~2 万元。")
    with r2:
        card("高度红线", "真高 120 m 以上属管制空域，需批准；微型无人机限 50 m。120 m 是相对地面投影的真实高度，楼顶起飞要按楼顶算。")
    with r3:
        card("八类管制区域", "机场周边、军事禁区、核设施、加油站与危化品仓储、港口与铁路电气化线路、射电天文台、重要文物等上方空域，未经批准不得飞行。")

    with st.expander("数据依据与公开来源"):
        st.markdown(
            "- **飞行性能**：DJI Mavic 3 官方参数为最长飞行 46 min、最大抗风 12 m/s、5000 mAh / 77 Wh；"
            "DJI Mini 4 Pro 为 34 min、最大抗风 10.7 m/s。本页按档案机型匹配抗风上限，官方续航取自档案。"
            "来源：[DJI Mavic 3 技术参数](https://www.dji.com/cn/mobile/support/product/mavic-3)、"
            "[DJI Mini 4 Pro 技术参数](https://www.dji.com/cn/support/product/mini-4-pro)。\n"
            "- **电池保养与更换**：DJI 官方保养手册建议每 100 次循环或 6 个月做一次标准充放电，"
            "电芯压差小于 0.1 V；循环超过 400 次时稳定性受影响，务必更换。本页电池健康分与 400 次红线按此口径。"
            "来源：[DJI 保养手册（PDF）](https://dl.djicdn.com/downloads/DJI_Dock_3/MTM/20251211/DJI_Dock_3_Matrice_4D_Maintenance_Manual_v1.2_zh-cn.pdf)。\n"
            "- **容量衰减**：公开 UAV 电池研究给出约 2.468 个百分点/100 个任务等效循环、80% 为常见寿命终点；"
            "本页寿命估算采用 4%/100 次的保守规划值，给高负载、高温和深度循环留余量，实际以 DJI App 的 FCC 满充容量为准。"
            "来源：[Nature 2026 UAV 电池退化研究](https://www.nature.com/articles/s41598-026-70252-8_reference.pdf)。\n"
            "- **法规与检查单**：《无人驾驶航空器飞行管理暂行条例》规定实名登记、真高 120 m 以上属管制空域；"
            "航前检查项参考民航局 MH/T 1069—2018 附录 A 作业前检查工作单。"
            "来源：[条例全文（PDF）](http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/MHGZ/202401/P020240115348470011000.pdf)、"
            "[MH/T 1069—2018（PDF）](http://www.caac.gov.cn/big5/www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/HYBZ/201904/P020240719361941543191.pdf)。")

    brief = f"""无人机飞行前简报
机型：{p['model']}｜电池循环 {p['cycles']} 次｜累计 {p['hours']} h
任务：{mission}｜空域：{airspace}｜时段：{period}
计划：{dur} min / {height} m / 挂载 {load} kg
条件：风速 {wind} m/s｜能见度 {vis} km｜电量 {battery}%
结论：{level} — {title}
预计续航 {est_endurance:.0f} min，安全航程 {safe_range:.1f} km，可用 {usable_min:.0f} min
原因：{'；'.join(reasons)}
"""
    st.download_button("下载这份起飞前简报", brief, file_name="飞行前简报.txt", width="stretch")

# ================= 3. 任务规划 =================
elif page == "任务规划":
    hero("03", "MISSION PLAN", "任务规划",
         "填场地和重叠率，算清每像素精度、要拍多少张、飞多久、带几块电池，再决定要不要分段作业。",
         ["精度", "航线", "电池预算"])

    CAMS = {
        "1/2.3 英寸 · 12MP": (6.17, 4000, 3000, 4.5),
        "1 英寸 · 20MP": (13.2, 5472, 3648, 8.8),
        "4/3 英寸 · 20MP": (17.3, 5280, 3956, 12.29),
    }
    p = st.session_state.profile
    left, right = st.columns([1, 1.618], gap="large")
    with left:
        section("场地与设备")
        cam = st.selectbox("相机", list(CAMS.keys()), index=2)
        a, b = st.columns(2)
        site_l = a.number_input("场地长 m", 20, 3000, 400, 10)
        site_w = b.number_input("场地宽 m", 20, 3000, 250, 10)
        alt = st.slider("飞行高度 m", 20, 400, 90)
        c, d = st.columns(2)
        front = c.slider("前向重叠 %", 50, 90, 75)
        side = d.slider("侧向重叠 %", 50, 90, 65)
        speed = st.slider("作业速度 m/s", 3.0, 20.0, 8.0, 0.5)
        st.caption(f"当前机型 {p['model']}，留 20% 返航余量后单电可用约 {p['endurance'] * 0.8:.0f} 分钟")

    sw, iw, ih, focal = CAMS[cam]
    gsd_m = alt * sw / (focal * iw)
    gsd_cm = gsd_m * 100
    foot_w, foot_h = gsd_m * iw, gsd_m * ih
    line_gap = foot_w * (1 - side / 100)
    photo_gap = foot_h * (1 - front / 100)
    lines = max(1, int(np.ceil(site_w / line_gap)) + 1)
    per_line = max(2, int(np.ceil(site_l / photo_gap)) + 1)
    photos = lines * per_line
    route_m = lines * site_l + (lines - 1) * line_gap
    fly_s = route_m / speed + lines * 4 + 60
    fly_min = fly_s / 60
    usable = p["endurance"] * 0.8
    batteries = max(1, int(np.ceil(fly_min / usable)))
    area_ha = site_l * site_w / 10000
    data_gb = photos * 6 / 1024

    with right:
        section("资源预算")
        hud([("GSD", f"{gsd_cm:.1f} cm/px"), ("LINES", f"{lines}"),
             ("PHOTOS", f"{photos}"), ("TIME", f"{fly_min:.0f} min"), ("电池", f"{batteries} 块")])
        m1, m2 = st.columns(2)
        m1.metric("单张覆盖", f"{foot_w:.0f} × {foot_h:.0f} m")
        m2.metric("覆盖效率", f"{area_ha / (fly_min / 60):.1f} 公顷/小时",
                  f"作业 {fly_min:.0f} min")
        m3, m4 = st.columns(2)
        m3.metric("航线总长", f"{route_m / 1000:.1f} km")
        m4.metric("照片占用", f"{data_gb:.1f} GB", "按 6 MB/张估算")

        if gsd_cm > 3:
            verdict("warn", "精度偏粗", "每像素超过 3 cm", "正射拼接够用，但看清线缆、裂缝这类细节不够。降到 70 m 左右可到 2 cm/px 级。")
        elif batteries > 3:
            verdict("warn", "要换电", f"约需 {batteries} 块电池", "建议按航线分段作业，每段结束回场换电，别等降到 20% 再返航。")
        else:
            verdict("safe", "一次能拍完", f"约 {fly_min:.0f} 分钟、{batteries} 块电池",
                    "高度与重叠率搭配合理，按航线飞完即可；起飞前确认风向，逆风段会额外耗电。")

    section("航线示意")
    xs, ys = [], []
    for i in range(lines):
        y = i * line_gap
        x0, x1 = (0, site_l) if i % 2 == 0 else (site_l, 0)
        xs += [x0, x1, None]
        ys += [y, y, None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=CYAN, width=2), name="航线"))
    fig.add_shape(type="rect", x0=0, y0=0, x1=site_l, y1=site_w, line=dict(color="#4D6BFE", width=1))
    fig.update_layout(title=f"{site_l} × {site_w} m 场地，{lines} 条航线", xaxis_title="m", yaxis_title="m",
                      yaxis=dict(scaleanchor="x", scaleratio=1), showlegend=False)
    chart(fig, 360)

    section("调参建议")
    c1, c2, c3 = st.columns(3)
    with c1:
        card("想要更清晰", f"目标 2 cm/px 对应高度约 {int(2 / 100 * focal * iw / sw)} m。降高度会让航线变密、照片翻倍。")
    with c2:
        card("想要更快", "重叠率从 75/65 降到 70/60，航线间距变大，时间能省一成多，但拼接容错变低。")
    with c3:
        card("地形起伏", "场地高低差超过 20 m 时按最低点算高度，否则高处会丢重叠、拼接出现空洞。")

    task_card = f"""任务规划卡
场地：{site_l} × {site_w} m（{area_ha:.2f} 公顷）
相机：{cam}｜高度 {alt} m｜GSD {gsd_cm:.1f} cm/px
重叠：前 {front}% / 侧 {side}%｜速度 {speed} m/s
航线：{lines} 条｜照片 {photos} 张｜航程 {route_m / 1000:.1f} km
时间：约 {fly_min:.0f} min｜电池 {batteries} 块｜数据 {data_gb:.1f} GB
"""
    st.download_button("下载任务卡", task_card, file_name="任务规划卡.txt", width="stretch")

# ================= 4. 飞完复盘 =================
elif page == "飞行复盘":
    hero("04", "FLIGHT REVIEW", "飞行复盘",
         "上传记录或直接用样例，识别四种飞行方式，标出异常片段，告诉你下次怎么飞更省电。",
         ["模式识别", "异常片段", "复盘报告"])

    with st.spinner("正在识别飞行模式…"):
        df, feats, sc, km, iso, labels = track_model()
    src = st.radio("数据来源", ["用内置样例（2500 段飞行记录）", "上传我的飞行记录 CSV"],
                   horizontal=True)
    if src.startswith("上传"):
        up = st.file_uploader("CSV 需包含：" + "、".join(feats), type=["csv"])
        if up is not None:
            try:
                df = pd.read_csv(up, encoding="utf-8-sig")
                df = df[feats].dropna()
                if len(df) < 20:
                    st.error("至少需要 20 条记录才能分析")
                    st.stop()
                z = sc.transform(df[feats])
                labels = km.predict(z)
                iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(z)
            except Exception as ex:
                st.error(f"读取失败：{ex}")
                st.stop()
        else:
            st.info("等待上传，先展示内置样例的分析结果。")

    df = df.reset_index(drop=True)
    df["簇"] = labels
    prof, names = name_patterns(df, labels, feats)
    anom = iso.predict(sc.transform(df[feats])) == -1
    anom_rate = anom.mean()

    hud([("SEGMENTS", f"{len(df)}"), ("PATTERNS", "4 类"),
         ("ANOMALY", f"{anom_rate:.1%}"), ("MODEL", "KMeans + iForest")])

    c1, c2 = st.columns([1, 1.618], gap="large")
    with c1:
        cnt = df["簇"].value_counts().sort_index()
        dfc = pd.DataFrame({"簇": cnt.index, "片段数": cnt.values,
                            "模式": [names[i][0] for i in cnt.index]})
        pie = px.pie(dfc, names="模式", values="片段数", hole=0.55,
                     color="模式", title="这次飞行的时间都花在哪",
                     color_discrete_sequence=["#4D6BFE", "#93B4FF", "#93A6B2", "#F59E0B"])
        pie.update_traces(textinfo="percent+label", showlegend=False)
        chart(pie, 330)
    with c2:
        pca = PCA(n_components=2, random_state=42).fit_transform(sc.transform(df[feats]))
        dfa = pd.DataFrame({"x": pca[:, 0], "y": pca[:, 1],
                            "模式": [names[c][0] for c in labels],
                            "异常": np.where(anom, "异常片段", "正常")})
        sca = px.scatter(dfa, x="x", y="y", color="异常",
                         hover_data={"模式": True, "x": False, "y": False},
                         color_discrete_map={"正常": "#94A3B8", "异常": "#DC2626"})
        sca.update_traces(marker=dict(size=5, opacity=0.7))
        sca.update_layout(xaxis_title="", yaxis_title="", xaxis_showticklabels=False, yaxis_showticklabels=False)
        chart(sca, 330)
        st.markdown('<div class="legend-note">每个点是一段飞行记录，红点为异常片段；位置越偏说明这段飞得越不像常规方式。</div>',
                    unsafe_allow_html=True)

    section("四种飞行模式")
    cols = st.columns(2)
    for i, c in enumerate(prof.index):
        r = prof.loc[c]
        with cols[i % 2]:
            card(names[c][0],
                 f"片段 {int((labels == c).sum())} 段｜平均 {r['平均速度_m_s']:.1f} m/s｜"
                 f"悬停 {r['悬停占比']:.0%}｜最长 {r['轨迹长度_km']:.1f} km｜最高 {r['最大高度_m']:.0f} m"
                 f"<br><br>{names[c][1]}")

    top_pat = df["簇"].map(lambda c: names[c][0]).value_counts().index[0]
    if st.button("保存本次复盘到档案", width="content"):
        DB.add_flight(p["name"], int(len(df)), float(anom_rate),
                      float(df["悬停占比"].mean()), float(df["最大高度_m"].max()), top_pat)
        st.success("已保存。去「使用分析」能看异常率与悬停占比的变化。")

    section("异常片段")
    dfx = df[anom].copy()
    if len(dfx):
        dfx["说明"] = dfx.apply(
            lambda r: "悬停过久，电池消耗偏快" if r["悬停占比"] > 0.3 else
            ("高度异常，注意净空与限高" if r["最大高度_m"] > df["最大高度_m"].quantile(0.95) else
             ("航迹弯曲，可能有绕飞或干扰" if r["轨迹直线度"] < df["轨迹直线度"].quantile(0.1) else
              "速度突变，操作偏急")), axis=1)
        show = dfx[feats + ["说明"]].head(12)
        table(show.to_dict("records"))
        st.caption(f"共筛出 {len(dfx)} 段异常（{anom_rate:.1%}），占比较高说明这次飞行整体偏激进。")
    else:
        st.success("没有检出异常片段，这次飞得很稳。")

    section("改进建议")
    hover_share = df["悬停占比"].mean()
    advice = []
    if hover_share > 0.22:
        advice.append(f"悬停占比 {hover_share:.0%} 偏高，悬停是耗电大户。拍摄时尽量用「到位即拍、拍完就走」，不要长时间原地悬停。")
    if anom_rate > 0.06:
        advice.append(f"异常片段占比 {anom_rate:.1%} 高于 5% 的基线，主要出现在速度突变与低直线度片段，下次打杆轻一点。")
    if df["最大高度_m"].max() > 120:
        advice.append(f"最高飞到 {df['最大高度_m'].max():.0f} m，已超过 120 m 限高，复盘时确认当时是否在限高区。")
    if not advice:
        advice.append("飞行方式平稳，电量分配合理，保持这个习惯。")
    for a in advice:
        st.markdown(f"- {a}")

    report = f"""无人机飞行复盘报告
片段数：{len(df)}｜异常占比：{anom_rate:.1%}
模式分布：
""" + "\n".join(
        f"- {names[c][0]}：{int((labels == c).sum())} 段，平均速度 {prof.loc[c,'平均速度_m_s']:.1f} m/s，"
        f"悬停 {prof.loc[c,'悬停占比']:.0%}" for c in prof.index) + "\n\n建议：\n" + "\n".join(f"- {a}" for a in advice) + "\n"
    st.download_button("下载复盘报告", report, file_name="飞行复盘报告.txt", width="stretch")

# ================= 4. 出故障了 =================
elif page == "故障自检":
    hero("05", "DIAGNOSIS", "故障自检",
         "把遥控器上的读数填进来，按历史故障数据排可能的原因，先判断还能不能飞、要不要送修。",
         ["原因排序", "处置", "维修费"])

    with st.spinner("正在比对故障特征…"):
        clf, acc, classes = fault_model()
    p = st.session_state.profile
    left, right = st.columns([1, 1.618], gap="large")
    with left:
        section("读到的数据")
        temp = st.slider("电机温度 ℃", 25, 100, 62, 1, format="%d ℃")
        vib = st.slider("振动幅度 mm/s", 0.0, 8.0, 2.4, 0.1, format="%.1f")
        volt = st.slider("电池电压 V", 3.0, 25.0, 21.2, 0.1, format="%.1f")
        sig = st.slider("信号强度 dBm", -95, -35, -58, 1, format="%d dBm")
        gps = st.slider("GPS 精度 m", 0.2, 8.0, 1.6, 0.1, format="%.1f")
        env = st.selectbox("飞行环境", ["电力线路", "建筑密集", "开阔郊区", "山区", "水面"])
        age = st.selectbox("机龄", ["1年以内", "1-3年", "3年以上"])
        st.caption(f"当前档案：{p['model']}｜循环 {p['cycles']} 次｜累计 {p['hours']} h")

    row = pd.DataFrame([{"电机温度_℃": temp, "振动幅度_mm_s": vib, "电池电压_V": volt,
                         "信号强度_dBm": sig, "GPS精度_m": gps, "巡检环境": env, "机龄": age}])
    proba = clf.predict_proba(row)[0]
    pm = dict(zip(classes, proba))
    top = max(pm, key=pm.get)
    kind, title, steps = FAULT_ADVICE.get(top, ("warn", top, []))

    with right:
        section("结论")
        if kind == "safe":
            verdict("safe", "HEALTHY", title,
                    f"各项读数都在正常区间，最可能的情况是「{top}」（{pm[top]:.0%}）。按常规航前检查继续使用即可。")
        else:
            cost, urgent = FAULT_COST.get(top, "—"), FAULT_URGENT.get(top, "中")
            verdict(kind, f"{urgent.upper()} · 维修预估 {cost}", title,
                    f"最可能的问题：{top}，概率 {pm[top]:.0%}。先按下面的步骤处理，不要带病继续飞。")

        order = sorted(pm, key=pm.get, reverse=True)
        cmap = {"正常": "#4D6BFE", "电机过热": "#DC2626", "电池异常": "#DC2626",
                "信号丢失": "#F59E0B", "GPS 漂移": "#93B4FF"}
        bar = go.Figure(go.Bar(
            x=[pm[k] for k in order], y=order, orientation="h",
            marker_color=[cmap.get(k, "#94A3B8") for k in order],
            text=[f"{pm[k]:.0%}" for k in order], textposition="outside"))
        bar.update_layout(title="故障概率排序", xaxis_tickformat=".0%",
                          xaxis_title="", yaxis_title="", xaxis_range=[0, 1.15], showlegend=False)
        chart(bar, 300)

    section("处置步骤")
    cols = st.columns(max(1, len(steps)))
    for i, s in enumerate(steps):
        with cols[i % len(cols)]:
            card(f"步骤 {i + 1}", s)

    section("送修红线")
    c1, c2, c3 = st.columns(3)
    with c1:
        card("电机", "温度持续高于 85 ℃、空载转动有金属摩擦声、桨叶停转不一致——立刻送修，别自己拆。")
    with c2:
        card("电池", "鼓包、单节压差大于 0.15 V、充电时异常发热——直接报废，不要尝试继续使用。")
    with c3:
        card("图传与 GPS", "同一地点反复丢图传、校准后仍漂移超过 3 m——检查馈线与指南针模块。")

    st.caption("提示：以上判断基于历史故障数据的统计规律，不替代厂家检测。涉及电池鼓包、冒烟等情况，先隔离到通风处再处理。")

# ================= 6. 电池台账 =================
elif page == "电池台账":
    hero("06", "BATTERY LOG", "电池台账",
         "多块电池一起管：循环、压差、外观三项定健康，告诉你下次用哪块、哪块该校准、哪块直接停用。",
         ["循环", "压差", "轮换"])

    if not p.get("batteries"):
        p["batteries"] = [dict(b) for b in DEFAULT_BATTERIES]

    dfb = pd.DataFrame(p["batteries"])
    dfb["健康分"] = dfb.apply(battery_score, axis=1)
    dfb["状态"] = dfb.apply(
        lambda r: "停用报废" if r["look"] == "鼓包/漏液" or r["diff"] > 0.15 or r["cycles"] >= 400
        else ("需校准" if r["diff"] > 0.1 or r["look"] == "轻微鼓包" or r["cycles"] >= 300 else "可用"), axis=1)
    dfb["剩余循环"] = (400 - dfb["cycles"]).clip(lower=0)

    bar = go.Figure(go.Bar(
        x=dfb["no"], y=dfb["cycles"],
        marker_color=["#DC2626" if c >= 400 else "#F59E0B" if c >= 300 else "#4D6BFE" for c in dfb["cycles"]],
        text=dfb["cycles"], textposition="outside"))
    bar.add_hline(y=400, line_dash="dash", line_color="#DC2626",
                  annotation_text="厂商更换红线 400 次", annotation_position="top right",
                  annotation_font_size=11)
    bar.update_layout(title="各电池循环次数", yaxis_title="次", xaxis_title="", showlegend=False)
    chart(bar, 280)

    cards = []
    for _, r in dfb.iterrows():
        cls = {"可用": "g", "需校准": "w", "停用报废": "d"}[r["状态"]]
        dot = {"可用": "", "需校准": " w", "停用报废": " d"}[r["状态"]]
        cards.append(
            f'<div class="batc"><div class="batc-h"><span class="bd{dot}"></span>{r["no"]}'
            f'<em class="{cls}">{r["状态"]}</em></div>'
            f'<div class="batc-score"><b>{int(r["健康分"])}</b><span>健康分 / 100</span></div>'
            f'<div class="batc-grid">'
            f'<div>循环<b>{int(r["cycles"])} 次</b></div><div>剩余<b>{int(r["剩余循环"])} 次</b></div>'
            f'<div>压差<b>{r["diff"]:.2f} V</b></div><div>外观<b>{r["look"]}</b></div></div></div>')
    st.markdown('<div class="bat-wrap">' + "".join(cards) + '</div>', unsafe_allow_html=True)

    usable = dfb[dfb["状态"] == "可用"].sort_values("cycles")
    if len(usable):
        nxt = usable.iloc[0]
        verdict("safe", "ROTATION", f"下次优先用 {nxt['no']}",
                f"它只循环了 {nxt['cycles']} 次，是台账里最年轻的。轮换使用能让几块电池老化更均匀。")
    worst = dfb.sort_values("健康分").iloc[0]
    if worst["状态"] != "可用":
        verdict("stop" if worst["状态"] == "停用报废" else "warn", "ATTENTION",
                f"{worst['no']} " + ("需要校准" if worst['状态'] == "需校准" else "应停用报废"),
                f"循环 {worst['cycles']} 次、压差 {worst['diff']} V、外观{worst['look']}。"
                + ("鼓包或压差超过 0.15 V 时不要充电，隔离到通风处按危废处理。" if worst["状态"] == "停用报废"
                   else "先做一次标准充放电：飞到 15% 落地，静置 2 小时后充满，再看压差是否回到 0.1 V 以内。"))

    section("寿命预测")
    dfb["估算容量"] = (100 - dfb["cycles"] * 0.04).clip(lower=0).round(1)
    dfb["距 80% 还剩"] = ((dfb["估算容量"] - 80) / 0.04).clip(lower=0).round(0)
    c1, c2 = st.columns([1.618, 1], gap="large")
    with c1:
        life = go.Figure(go.Bar(
            x=dfb["估算容量"], y=dfb["no"], orientation="h",
            marker_color=["#DC2626" if v < 80 else "#F59E0B" if v < 90 else "#4D6BFE"
                          for v in dfb["估算容量"]],
            text=[f"{v:.0f}%" for v in dfb["估算容量"]], textposition="outside"))
        life.add_vline(x=80, line_dash="dash", line_color="#DC2626",
                       annotation_text="80% 容量参考线", annotation_position="bottom right",
                       annotation_font_size=11)
        life.update_layout(title="按循环数估算的容量", xaxis_range=[0, 108], xaxis_title="")
        chart(life, 300)
    with c2:
        young = dfb.sort_values("cycles").iloc[0]
        weak = dfb.sort_values("估算容量").iloc[0]
        st.markdown(
            f"- 最年轻的 **{young['no']}** 估算容量 **{young['估算容量']:.0f}%**，"
            f"到 80% 还剩约 **{int(young['距 80% 还剩'])} 次循环**，按每周 2 次约 "
            f"**{young['距 80% 还剩'] / 104:.1f} 年**（纯循环口径，不含日历老化）。\n"
            f"- 最弱的是 **{weak['no']}**：估算 **{weak['估算容量']:.0f}%**，"
            + ("已经跌破 80%，不要再执行远距离任务。\n" if weak["估算容量"] < 80
               else f"距 80% 还有约 {int(weak['距 80% 还剩'])} 个循环。\n")
            + "- 长期存放充到 **40%–65%**，每 3 个月做一次完整充放；满电或空电存放超过 10 天都会加速衰减。")
        st.caption("容量按每 100 次循环衰减约 4% 估算，实际以大疆 App 的 FCC（满充容量）为准；80% 是研究常用的容量寿命终点，厂商更换红线仍以 400 次为准，两者同时看。")

    with st.expander("登记或修改一块电池"):
        st.caption("选择已有电池可直接改循环、压差和外观；保存后飞机状态、保养计划和使用分析会同步刷新。")
        _bat_nos = [b["no"] for b in p["batteries"]]
        _target = st.selectbox("选择电池", ["新增"] + _bat_nos, key="battery_edit_target")
        _base = next((b for b in p["batteries"] if b["no"] == _target), None)
        if _base is None:
            _next_no = "B" + str(len(_bat_nos) + 1) if _bat_nos else "A1"
            _base = dict(no=_next_no, cycles=20, diff=0.03, look="正常")
        else:
            _next_no = _base["no"]
        with st.form("add_battery"):
            f1, f2, f3, f4 = st.columns(4)
            no = f1.text_input("编号", _next_no, key=f"bt_no_{_target}")
            cycles = f2.number_input("循环次数", 0, 600, int(_base["cycles"]), key=f"bt_cyc_{_target}")
            diff = f3.number_input("电芯压差 V", 0.0, 0.5, float(_base["diff"]), 0.01, key=f"bt_diff_{_target}")
            look = f4.selectbox("外观", ["正常", "轻微鼓包", "鼓包/漏液"],
                                index=["正常", "轻微鼓包", "鼓包/漏液"].index(_base["look"]),
                                key=f"bt_look_{_target}")
            if st.form_submit_button("保存电池", width="stretch"):
                p["batteries"] = [b for b in p["batteries"] if b["no"] != no]
                p["batteries"].append(
                    dict(no=no, cycles=int(cycles), diff=float(diff), look=look))
                sync_profile(p)
                st.rerun()

    section("保养与更换口径")
    k1, k2, k3 = st.columns(3)
    with k1:
        card("什么时候保养", "循环每满 100 次，或存放满 6 个月，做一次标准充放电；长期不用存 40%~65%，每 3 个月补一次电。")
    with k2:
        card("什么时候换", "循环超过 400 次稳定性明显下降，官方要求更换；鼓包、漏液、破损直接停用，不做维修。")
    with k3:
        card("压差怎么看", "静置后单节压差 ≤0.1 V 为正常；0.1~0.15 V 做一次校准；>0.15 V 或连续两次校准无效则更换。")
    st.caption("以上口径来自 DJI 官方保养手册；原文与法规依据见「起飞决策 → 数据依据与公开来源」。")

    export = "电池台账\n" + "\n".join(
        f"{r['no']}｜循环 {r['cycles']}｜压差 {r['diff']} V｜{r['look']}｜健康 {r['健康分']}｜{r['状态']}"
        for _, r in dfb.iterrows())
    st.download_button("导出台账", export, file_name="电池台账.txt", width="stretch")

# ================= 7. 保养计划 =================
elif page == "保养计划":
    hero("07", "CARE PLAN", "保养计划",
         "按循环、飞行小时和机龄排出保养节点，再算一年维护预算，别让小问题拖成炸机。",
         ["排期", "预算", "习惯"])

    p = st.session_state.profile
    life_left = max(0, 100 - p["cycles"] / 400 * 100)
    cycles_left = max(0, 400 - p["cycles"])

    hud([("电池", f"{life_left:.0f}% 剩余"), ("AVG CYCLES", f'{p["cycles"]} 次'),
         ("HOURS", f'{p["hours"]} h'), ("上次保养", f'{p["last_service"]} 月')])

    c1, c2 = st.columns([1, 1.618], gap="large")
    with c1:
        st.markdown(
            f'<div class="ring" style="--p:{life_left:.0f}"><div class="in">'
            f'<b>{life_left:.0f}%</b><span>BATTERY LEFT</span></div></div>',
            unsafe_allow_html=True)
        st.caption(f"按当前电池台账平均 {p['cycles']} 次循环、DJI 官方 400 次更换红线估算，还剩约 {cycles_left} 次。")
    with c2:
        now_m = date.today().month
        since = (now_m - p["last_service"]) % 12
        items = [
            ("桨叶检查", 3, 0),
            ("电机轴承清洁", 6, 40),
            ("机身螺丝紧固", 6, 0),
            ("电池满充满放校准", 4, 0),
            ("云台与镜头清洁", 3, 0),
            ("固件与指南针校准", 2, 0),
        ]
        rows = []
        for name, period, cost in items:
            due = period - since
            if due == 0:
                left_txt, state = "本月", "该做了"
            elif due < 0:
                left_txt, state = f"已逾期 {-due} 个月", "该做了"
            elif due == 1:
                left_txt, state = "下个月", "快到期"
            else:
                left_txt, state = f"{due} 个月", "正常"
            rows.append({"保养项": name, "周期": f"{period} 个月", "下次": left_txt,
                         "预估费用": f"{cost} 元" if cost else "自检", "状态": state})
        table(rows)
        st.caption("“下次”按上次保养月份推算；改设备档案里的保养月份可重新排期。")

    section("年度预算")
    battery_cost = 0 if p["cycles"] < 150 else (380 if p["cycles"] < 250 else 780)
    year_cost = battery_cost + 120 + 60 + (200 if p["hours"] > 100 else 0)
    c1, c2, c3 = st.columns(3)
    c1.metric("易损件", "80 ~ 200 元", "桨叶 + 螺丝")
    c2.metric("电池", f"{battery_cost} 元" if battery_cost else "今年可不换", f"按平均 {p['cycles']} 次循环")
    c3.metric("年度合计", f"{year_cost} 元", "不含炸机维修")
    st.caption("炸机维修通常是保养费用的 5~10 倍，定期保养是最划算的保险。")

    section("四个习惯")
    cols = st.columns(4)
    for col, (t, b) in zip(cols, [
        ("电池别满电存放", "长期不用放到 40%~60%，每 3 个月补一次电，避免鼓包。"),
        ("降落别猛刹", "急停会让电机与机臂承受数倍冲击，落地前先减速。"),
        ("风大不硬飞", "超过机型抗风上限强行起飞，是最常见的炸机原因。"),
        ("每次擦镜头", "海盐、沙尘附着会划伤镀膜，降落顺手擦一下。"),
    ]):
        with col:
            card(t, b)

    st.download_button("下载保养清单",
                       "保养清单\n" + "\n".join(f"- {r['保养项']}（周期 {r['周期']}，{r['下次']}）" for r in rows),
                       file_name="保养清单.txt", width="stretch")

# ================= 8. 我的档案 =================
elif page == "我的档案":
    hero("08", "PROFILE HUB", "我的档案",
         "每一架飞机单独记机型、飞行小时、电池和保养月份；出门前选对档案，所有判断都按这一架算。",
         ["多档案", "一键切换", "导入导出"])

    p = st.session_state.profile
    names = list(st.session_state.profiles)
    lp = p.get("last_preflight")
    st.markdown(
        f'<div class="card" style="border-left-color:#4D6BFE">'
        f'<h4 style="font-size:17px">{p["name"]}</h4>'
        f'<p>{p["model"]}｜官方续航 {p["endurance"]} min｜巡航 {p["cruise"]} m/s'
        f'｜{p.get("note") or "未填备注"}</p></div>', unsafe_allow_html=True)
    hud([("档案", f"{len(names)} 架"), ("累计", f'{p["hours"]} h'),
         ("平均循环", f'{p["cycles"]} 次'), ("电池", f'{len(p.get("batteries", []))} 块'),
         ("上次评估", lp["level"] if lp else "未评估")])

    section("切换档案")
    st.caption("点一下就切过去，顶部档案切换也跟着变；各档案的电池台账和上次评估互不影响。")
    cols = st.columns(min(4, len(names)))
    for i, nm in enumerate(names):
        with cols[i % len(cols)]:
            on = nm == st.session_state.active
            if st.button(f"{'● ' if on else ''}{nm}", key=f"sw_{nm}", width="content",
                         type="primary" if on else "secondary"):
                if not on:
                    st.session_state.active = nm
                    st.query_params.update({"profile": nm})
                    st.session_state["_url_profile_applied"] = nm
                    st.rerun()

    section("档案总览")
    rows = []
    for nm, d in st.session_state.profiles.items():
        lp = d.get("last_preflight")
        rows.append({"档案": nm, "机型": d["model"], "官方续航": f'{d["endurance"]} min',
                     "累计小时": f'{d["hours"]} h', "平均循环": f'{fleet_cycles(d)} 次',
                     "电池块数": len(d.get("batteries", [])),
                     "上次评估": lp["level"] if lp else "未评估"})
    table(rows)
    st.caption("手机窄屏下可左右滑动查看全部列。")

    section("新建一架飞机")
    with st.expander("填写新档案", expanded=len(names) == 1):
        with st.form("create_profile_form"):
            g1, g2, g3 = st.columns(3)
            new_name = g1.text_input("档案名称", next_profile_name("我的无人机 2"))
            new_model = g2.selectbox("机型", MODELS)
            new_note = g3.text_input("备注", "如：航拍主力 / 备用机")
            g4, g5, g6 = st.columns(3)
            new_end = g4.number_input("官方续航 min", 5, 90, 34)
            new_hours = g5.number_input("累计飞行小时", 0, 2000, 0)
            new_cycles = g6.number_input("首块电池循环", 0, 500, 0, help="建档后可在电池台账继续登记更多电池")
            g7, g8, g9 = st.columns(3)
            new_cap = g7.number_input("电池容量 mAh", 1000, 30000, 5000, 500)
            new_cruise = g8.number_input("巡航速度 m/s", 2.0, 30.0, 12.0, 0.5)
            new_year = g9.number_input("购入年份", 2015, 2026, 2025)
            new_service = st.slider("上次保养月份", 1, 12, 9)
            if st.form_submit_button("创建并切换过去", width="stretch", type="primary"):
                nm = new_name.strip() or next_profile_name()
                if nm in st.session_state.profiles:
                    st.error(f"已有名为「{nm}」的档案，换一个名字。")
                else:
                    fresh = make_profile(
                        nm, model=new_model, note=new_note, endurance=int(new_end),
                        hours=int(new_hours), cycles=int(new_cycles), capacity=int(new_cap),
                        cruise=float(new_cruise), buy_year=int(new_year),
                        last_service=int(new_service))
                    fresh.setdefault("meta", {})["onboarded"] = True
                    st.session_state.profiles[nm] = fresh
                    sync_profile(fresh)
                    st.session_state.active = nm
                    st.success(f"已建立「{nm}」")
                    st.rerun()

    section("编辑当前档案")
    with st.expander(f"修改「{p['name']}」的信息"):
        with st.form("edit_profile_form"):
            e1, e2, e3 = st.columns(3)
            ed_name = e1.text_input("档案名称", p["name"])
            _emo = model_options(p["model"])
            ed_model = e2.selectbox("机型", _emo, index=_emo.index(p["model"]))
            ed_note = e3.text_input("备注", p.get("note", ""))
            e4, e5, e6 = st.columns(3)
            ed_end = e4.number_input("官方续航 min", 5, 90, p["endurance"])
            ed_hours = e5.number_input("累计飞行小时", 0, 2000, p["hours"])
            ed_cycles = e6.number_input("平均循环（电池台账自动同步）", 0, 500, p["cycles"], disabled=True)
            e7, e8, e9 = st.columns(3)
            ed_cap = e7.number_input("电池容量 mAh", 1000, 30000, max(1000, min(30000, int(p["capacity"]))), 500)
            ed_cruise = e8.number_input("巡航速度 m/s", 2.0, 30.0, p["cruise"], 0.5)
            ed_year = e9.number_input("购入年份", 2015, 2026, p["buy_year"])
            ed_service = st.slider("上次保养月份", 1, 12, p["last_service"])
            if st.form_submit_button("保存修改", width="stretch"):
                old = p["name"]
                nm = ed_name.strip() or old
                if nm != old and nm in st.session_state.profiles:
                    st.error(f"已有名为「{nm}」的档案。")
                else:
                    p.update(model=ed_model, note=ed_note, endurance=int(ed_end),
                             hours=int(ed_hours), cycles=int(ed_cycles), capacity=int(ed_cap),
                             cruise=float(ed_cruise), buy_year=int(ed_year),
                             last_service=int(ed_service), name=nm)
                    if nm != old:
                        DB.rename_profile(old, nm)
                        sync_profile(p)
                        st.session_state.profiles = {
                            (nm if k == old else k): v for k, v in st.session_state.profiles.items()}
                        st.session_state.active = nm
                    else:
                        sync_profile(p)
                    st.success("已保存")
                    st.rerun()

    section("复制与删除")
    d1, d2, d3 = st.columns([1, 1, 1.4])
    if d1.button("复制当前档案", width="stretch"):
        base = next_profile_name(f'{p["name"]} 副本')
        cp = {**p, "name": base,
              "batteries": [dict(b) for b in p.get("batteries", [])],
              "last_preflight": dict(p["last_preflight"]) if p.get("last_preflight") else None}
        st.session_state.profiles[base] = cp
        sync_profile(cp)
        st.session_state.active = base
        st.success(f"已复制为「{base}」")
        st.rerun()
    if d2.button("删除当前档案", width="stretch", disabled=len(names) <= 1):
        gone = p["name"]
        DB.delete_profile(gone)
        st.session_state.profiles.pop(gone, None)
        st.session_state.active = list(st.session_state.profiles)[0]
        st.warning(f"已删除「{gone}」")
        st.rerun()
    d3.caption("删除只影响本机这份档案，导出过的备份文件不受影响。")

    section("备份与恢复")
    import json as _json
    b1, b2 = st.columns(2)
    with b1:
        payload = _json.dumps(st.session_state.profiles, ensure_ascii=False, indent=2)
        st.download_button("导出全部档案（JSON）", payload,
                           file_name="DroneCare_档案备份.json", width="stretch")
    with b2:
        up = st.file_uploader("导入档案备份", type=["json"], key="import_profiles")
        if up is not None:
            try:
                data = _json.loads(up.read().decode("utf-8"))
                ok = 0
                for nm, d in data.items():
                    if isinstance(d, dict) and "model" in d:
                        prof_new = make_profile(nm)
                        prof_new.update({k: v for k, v in d.items() if k in prof_new})
                        st.session_state.profiles[nm] = prof_new
                        sync_profile(prof_new)
                        ok += 1
                st.success(f"导入 {ok} 份档案，同名档案已覆盖")
                st.rerun()
            except Exception as ex:
                st.error(f"文件解析失败：{ex}")
    st.caption("云端会话关闭后内存档案会清空，重要数据建议定期导出 JSON 备份。")

# ================= 9. 使用分析 =================
elif page == "使用分析":
    hero("09", "INSIGHTS", "使用分析",
         "把每次起飞评估和飞行复盘攒起来，按当前档案算可飞率、风险趋势、异常率与电池衰减，给出只针对这架飞机的建议。",
         ["档案视角", "趋势", "针对性建议"])

    pf = DB.records(p["name"], "preflights", 500)
    fl = DB.records(p["name"], "flights", 500)
    dfp = pd.DataFrame(pf)
    dff = pd.DataFrame(fl)
    for d in (dfp, dff):
        if len(d) and "ts" in d:
            d["时间"] = pd.to_datetime(d["ts"], errors="coerce")

    n_pf, n_fl = len(pf), len(fl)
    ok_rate = (dfp["level"].eq("低风险").mean()) if n_pf else None
    anom_avg = dff["anomaly_rate"].mean() if n_fl else None
    hover_avg = dff["hover_share"].mean() if n_fl else None

    hud([("档案", p["name"]), ("起飞评估", f"{n_pf} 次"),
         ("飞行复盘", f"{n_fl} 次"),
         ("可飞率", f"{ok_rate:.0%}" if ok_rate is not None else "—"),
         ("异常率", f"{anom_avg:.1%}" if anom_avg is not None else "—")])

    if n_pf == 0 and n_fl == 0:
        card("这个档案还没有记录",
             "去「起飞决策」点一次「把这次评估记入档案」，飞完在「飞行复盘」点「保存本次复盘到档案」。攒到 3 条以上，趋势才有意义。")

    if n_pf or n_fl:
        section("出勤与风险")
        c1, c2 = st.columns([1, 1.618], gap="large")
        with c1:
            if n_pf:
                order = ["低风险", "中风险", "高风险", "极高风险"]
                cnt = dfp["level"].value_counts().reindex(order).fillna(0)
                bar = go.Figure(go.Bar(
                    x=cnt.index, y=cnt.values,
                    marker_color=["#4D6BFE", "#F59E0B", "#DC2626", "#DC2626"],
                    text=[f"{int(v)}" for v in cnt.values], textposition="outside"))
                bar.update_layout(title="起飞评估等级分布", yaxis_title="次数", xaxis_title="")
                chart(bar, 300)
            else:
                st.caption("还没有起飞评估记录。")
        with c2:
            if n_pf:
                dfp["月"] = dfp["时间"].dt.strftime("%Y-%m")
                g = dfp.groupby("月").apply(lambda x: (x["level"] == "低风险").mean(), include_groups=False)
                line = go.Figure(go.Scatter(x=g.index, y=g.values, mode="lines+markers",
                                            line=dict(color="#4D6BFE", width=2.4),
                                            marker=dict(size=7), fill="tozeroy",
                                            fillcolor="rgba(34,211,238,.10)"))
                line.update_layout(title="每月可飞率", yaxis_tickformat=".0%",
                                   yaxis_range=[0, 1.05], xaxis_title="", yaxis_title="")
                chart(line, 300)
            else:
                st.caption("记录够多之后，这里会显示可飞率的月度走势。")

        section("飞行表现")
        if n_fl:
            c1, c2 = st.columns(2)
            with c1:
                dff_s = dff.sort_values("时间")
                trend = go.Figure()
                trend.add_trace(go.Scatter(x=dff_s["时间"], y=dff_s["anomaly_rate"] * 100,
                                           mode="lines+markers", name="异常片段占比",
                                           line=dict(color="#DC2626", width=2)))
                trend.add_trace(go.Scatter(x=dff_s["时间"], y=dff_s["hover_share"] * 100,
                                           mode="lines+markers", name="悬停占比",
                                           line=dict(color="#64748B", width=2)))
                trend.update_layout(title="异常率与悬停占比", yaxis_title="%", xaxis_title="")
                chart(trend, 300)
            with c2:
                bats = pd.DataFrame(p.get("batteries", []))
                if len(bats):
                    bats["健康分"] = bats.apply(battery_score, axis=1)
                    bats = bats.sort_values("健康分")
                    b = go.Figure(go.Bar(
                        x=bats["健康分"], y=bats["no"], orientation="h",
                        marker_color=["#DC2626" if s < 60 else "#F59E0B" if s < 80 else "#4D6BFE"
                                      for s in bats["健康分"]],
                        text=bats["健康分"], textposition="outside"))
                    b.update_layout(title="电池健康排序", xaxis_range=[0, 108], xaxis_title="")
                    chart(b, 300)
        else:
            st.caption("还没有飞行复盘记录。飞完在「飞行复盘」点保存，这里会出现异常率与悬停习惯。")

    section("这架飞机的画像")
    tips = []
    if n_pf == 0 and n_fl == 0:
        st.caption("有 3 次以上记录后，这里会给出任务偏好、平均风速、常用高度和飞行习惯画像。")
    if n_pf:
        top_mission = dfp["mission"].mode().iat[0]
        avg_wind = dfp["wind"].mean()
        avg_h = dfp["height"].mean()
        night = (dfp["时间"].dt.hour >= 18).mean()
        st.markdown(f"- 最常飞的任务：**{top_mission}**；平均风速 **{avg_wind:.1f} m/s**；平均计划高度 **{avg_h:.0f} m**。")
        if ok_rate is not None and ok_rate < 0.65:
            tips.append(("可飞率偏低", f"记录的 {n_pf} 次里只有 {ok_rate:.0%} 判为低风险，多数卡在风速或电量。建议把起飞时间往前挪，避开午后阵风，并养成出门前先看实时风速的习惯。"))
        elif ok_rate is not None and ok_rate < 0.8:
            tips.append(("可飞率中等", f"{ok_rate:.0%} 的评估能直接飞，剩下多是被风速或电量卡住。把起飞窗口收窄到风小的时段，可飞率能再提一截。"))
        elif ok_rate is not None:
            tips.append(("出勤质量不错", f"{ok_rate:.0%} 的评估可以直接飞，说明选时段和场地比较稳。保持现在的判断习惯即可。"))
        if night > 0.3:
            tips.append(("夜航占比高", f"约 {night:.0%} 的评估在 18 点后，夜航要额外检查避障灯与视距，尽量在熟悉的场地飞。"))
    if n_fl:
        if anom_avg > 0.06:
            tips.append(("异常率高于基线", f"平均 {anom_avg:.1%}，高于 5% 的基线。多为速度突变与低直线度，下次打杆轻一点，长航线提前减速。"))
        if hover_avg > 0.22:
            tips.append(("悬停偏多", f"平均悬停占比 {hover_avg:.0%}，悬停最耗电。拍摄改成「到位即拍、拍完就走」，同样电量能多拍两三成画面。"))
        top_pat = dff["top_pattern"].mode().iat[0] if n_fl else ""
        st.markdown(f"- 最主要的飞行模式：**{top_pat}**。")
        if hover_avg <= 0.22 and anom_avg <= 0.06:
            tips.append(("飞行习惯稳定", "异常率和悬停占比都在健康区间，电量分配合理，保持。"))
    bats_now = pd.DataFrame(p.get("batteries", []))
    if len(bats_now):
        worst = bats_now.assign(
            健康=bats_now.apply(battery_score, axis=1)
        ).sort_values("健康").iloc[0]
        if worst["cycles"] >= 300 or worst["look"] != "正常":
            tips.append(("电池该优先处理", f'{worst["no"]} 已循环 {worst["cycles"]} 次、外观「{worst["look"]}」。先做一次标准充放电校准，压差仍 >0.15 V 就换掉。'))
    if (date.today().month - p["last_service"]) % 12 >= 4:
        tips.append(("保养已经拖后", f'距上次保养约 {(date.today().month - p["last_service"]) % 12} 个月，优先检查桨叶裂纹和电机轴承，这两项占炸机原因的一半以上。'))
    if n_pf + n_fl < 3:
        tips.append(("样本还太少", "记录不到 3 条，趋势只能当参考。多用几次「记入档案」，建议会更贴合这架飞机。"))

    section("下次怎么改")
    if tips:
        for t, b in tips:
            card(t, b)
    else:
        card("暂时没有需要改的", "各项记录都在健康区间，按现在的习惯继续飞。")

    section("多档案对比")
    rows = []
    for nm, d in st.session_state.profiles.items():
        rp = DB.records(nm, "preflights", 500)
        rf = DB.records(nm, "flights", 500)
        rows.append({
            "档案": nm,
            "机型": d["model"],
            "累计小时": d["hours"],
            "起飞评估": len(rp),
            "可飞率": f"{sum(1 for x in rp if x['level'] == '低风险') / len(rp):.0%}" if rp else "—",
            "复盘次数": len(rf),
            "平均异常率": f"{sum(x['anomaly_rate'] for x in rf) / len(rf):.1%}" if rf else "—",
        })
    table(rows)
    if len(rows) > 1:
        st.caption("哪架飞机更省心、哪架更容易出状况，一眼能对比出来。")

    with st.expander("数据与备份"):
        cnt = DB.counts(p["name"])
        st.markdown(f"当前档案共 {cnt['preflights']} 条起飞评估、{cnt['flights']} 条复盘记录。")
        if n_pf or n_fl:
            export = pd.concat([dfp.assign(类型="起飞评估"), dff.assign(类型="飞行复盘")],
                               ignore_index=True) if n_fl else dfp.assign(类型="起飞评估")
            st.download_button("导出本档案记录（CSV）",
                               export.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{p['name']}_使用记录.csv", width="stretch")
        st.caption("数据库文件 data/dronecare.db；云端容器重建会重置，重要数据请定期导出。")

# ================= 10. 合规与证件 =================
elif page == "合规与证件":
    hero("10", "登记", "合规与证件",
         "实名登记、责任险、执照、常飞空域集中在一处；快到期会提前提醒，起飞评估也会把过期证件算进风险。",
         ["到期提醒", "证件归档", "空域自查"])

    meta = dict(p.get("meta", {}))
    reg_ok = meta.get("reg_status") == "已登记" and bool(meta.get("reg_no"))
    ins_raw = meta.get("insurance_expire", "")
    ins_day, ins_days = None, None
    if ins_raw:
        try:
            ins_day = date.fromisoformat(ins_raw)
            ins_days = (ins_day - date.today()).days
        except Exception:
            ins_day = None
    lic = meta.get("license") or "未填写"

    hud([("实名登记", "已完成" if reg_ok else "待完成"),
         ("责任险", ("剩 %d 天" % ins_days) if ins_days is not None and ins_days >= 0 else ("已过期" if ins_days is not None else "未填写")),
         ("执照", lic), ("常飞区域", meta.get("home_area") or "未填写")])

    section("证件状态")
    if reg_ok:
        verdict("safe", "REGISTRATION", "实名登记有效", f'登记号 {meta.get("reg_no")}。机身二维码建议打印张贴，便于地面核查。')
    else:
        verdict("warn", "REGISTRATION", "实名登记还没补齐",
                "在 UOM 平台（uom.caac.gov.cn）完成登记，生成二维码贴机身；登记后再到公安小程序备案。")
    if ins_days is None:
        card("责任险未填写", "经营性飞行和小型以上无人机的非经营性飞行，按规定要投保责任险。把到期日填进来，系统会提前 30 天提醒。")
    elif ins_days < 0:
        verdict("stop", "保险", f"责任险已过期 {abs(ins_days)} 天", "过期期间飞行，发生事故要自己承担全部损失，先去续保。")
    elif ins_days <= 30:
        verdict("warn", "保险", f"责任险还有 {ins_days} 天到期", "建议本周续保，避免出现空档期。")
    else:
        verdict("safe", "保险", f"责任险有效，剩余 {ins_days} 天", f"到期日 {ins_day.isoformat()}，系统会在 30 天内再次提醒。")

    section("更新证件信息")
    with st.form("compliance_form"):
        c1, c2 = st.columns(2)
        f_reg = c1.selectbox("实名登记状态", ["已登记", "还没登记", "不确定"],
                             index=["已登记", "还没登记", "不确定"].index(meta.get("reg_status", "不确定")))
        f_no = c2.text_input("登记编号", meta.get("reg_no", ""))
        c3, c4 = st.columns(2)
        f_lic = c3.selectbox("执照 / 资质",
                             ["未取得", "无需执照（微型/轻型）", "培训合格证", "CAAC 执照"],
                             index=["未取得", "无需执照（微型/轻型）", "培训合格证", "CAAC 执照"].index(lic)
                             if lic in ["未取得", "无需执照（微型/轻型）", "培训合格证", "CAAC 执照"] else 0)
        f_area = c4.text_input("常飞区域", meta.get("home_area", ""))
        c5, c6 = st.columns(2)
        f_has = c5.checkbox("已投保责任险", value=bool(ins_raw))
        f_date = c6.date_input("保险到期日",
                               value=ins_day if ins_day else date.today() + timedelta(days=365),
                               disabled=not f_has)
        if st.form_submit_button("保存证件信息", width="stretch", type="primary"):
            meta.update(reg_status=f_reg, reg_no=f_no, license=f_lic,
                        home_area=f_area,
                        insurance_expire=f_date.isoformat() if f_has else "")
            p["meta"] = meta
            sync_profile(p)
            st.success("已更新，起飞评估会按新状态判断")
            st.rerun()

    section("空域自查（每次换场地重做一遍）")
    st.markdown(
        "1. 打开 [UOM 平台](https://uom.caac.gov.cn) 或它的手机 App，查当前位置是否在适飞空域。\n"
        "2. 微型 ≤50 m、轻型 ≤120 m、视距内、非商业，在适飞空域内通常无需单独申请；超出就要提前报备。\n"
        "3. 机场净空区、人员密集区、临时管制区一律避开；不确定就换点。\n"
        "4. 到 [公安管理平台](https://uom.caac.gov.cn) 完成备案，机身贴好登记二维码。")
    if st.button("把合规项加入我的检查清单", width="content"):
        extra = ["已完成实名登记", "空域已确认或已报备", "责任保险在有效期"]
        p["checks"] = list(dict.fromkeys(list(p.get("checks", [])) + extra))
        sync_profile(p)
        st.success("已加入，下次起飞检查会带上这三项")
