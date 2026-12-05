"""Stream rba-dataset.zip (no 9 GB unzip needed) and keep: all users with user_id % 50 == 0, plus every user with a confirmed account takeover.
Usage: python src/extract_rba.py data/rba/rba-dataset.zip sub.parquet"""
import sys, io, zipfile, pandas as pd
zp,out=sys.argv[1:3]
def lines():
    z=zipfile.ZipFile(zp); f=z.open('rba-dataset.csv'); hdr=f.readline(); yield hdr
    for ln in f: yield ln
# pass 1: users with a confirmed ATO (last column True)
ato=set(); n=0
for i,ln in enumerate(lines()):
    if i and ln.rstrip().endswith(b',True'):
        ato.add(int(ln.split(b',',3)[2]))
print('ATO users',len(ato),flush=True)
# pass 2: sample
keep=[]; hdr=None
for i,ln in enumerate(lines()):
    if i==0: hdr=ln; continue
    u=int(ln.split(b',',3)[2])
    if u%50==0 or u in ato: keep.append(ln)
df=pd.read_csv(io.BytesIO(hdr+b''.join(keep)))
df=df[['Login Timestamp','User ID','Round-Trip Time [ms]','IP Address','Country','ASN','User Agent String','Browser Name and Version','OS Name and Version','Device Type','Login Successful','Is Attack IP','Is Account Takeover']]
df.columns=['ts','uid','rtt','ip','country','asn','ua','browser','os','device','succ','attip','ato']
df['ts']=pd.to_datetime(df['ts']); df=df.sort_values('ts',kind='stable').reset_index(drop=True); df.to_parquet(out)
print(len(df),df.uid.nunique(),int(df.succ.sum()),int(df.attip.sum()),int(df.ato.sum()))
