# generates fig_states.tex : snapshots of the two zero-temperature states and their lowest excitations
N=4
def is_alpha(i,j): return (i+j)%2==0
def beta_col(i,j): return 1 if i%2==0 else 2
def comp(c): return 3-c
def gs_corner(i,j): return 3 if is_alpha(i,j) else beta_col(i,j)
def gs_h(i,j):   # edge site between (i,j),(i+1,j)
    b=(i,j) if not is_alpha(i,j) else (i+1,j); return comp(beta_col(*b))
def gs_v(i,j):
    b=(i,j) if not is_alpha(i,j) else (i,j+1); return comp(beta_col(*b))
COL={1:'ColBlue!30',2:'ColGreen',3:'ColRed'}
def panel(kind,xoff,label,sub):
    L=[r'\begin{scope}[xshift=%.2fcm]'%xoff]
    for k in range(N+1):
        L.append(r'\draw[black!40] (%d,0)--(%d,%d);'%(k,k,N)); L.append(r'\draw[black!40] (0,%d)--(%d,%d);'%(k,N,k))
    for i in range(N):
        for j in range(N):
            if (i+j)%2==0: a,b=(i+.5,j),(i+.5,j+1)
            else: a,b=(i,j+.5),(i+1,j+.5)
            if kind=='M': L.append(r'\draw[line width=1.6pt,black] (%.1f,%.1f)--(%.1f,%.1f);'%(a+b))
            else: L.append(r'\draw[line width=1.0pt,CairoOrange] (%.1f,%.1f)--(%.1f,%.1f);'%(a+b))
    for i in range(N):
        for j in range(N+1):
            c=gs_h(i,j) if kind=='P' else 1
            L.append(r'\node[bs,fill=%s] at (%.1f,%d) {};'%(COL[c],i+.5,j))
    for i in range(N+1):
        for j in range(N):
            c=gs_v(i,j) if kind=='P' else 1
            L.append(r'\node[bs,fill=%s] at (%d,%.1f) {};'%(COL[c],i,j+.5))
    for i in range(N+1):
        for j in range(N+1):
            c=gs_corner(i,j) if kind=='P' else 2
            L.append(r'\node[as,fill=%s] at (%d,%d) {};'%(COL[c],i,j))
    if kind=='P':
        assert gs_corner(1,3)==3 and gs_corner(3,4)==2 and gs_corner(3,1)==3 and gs_h(2,1)==2 and gs_h(3,1)==2
        L.append(r'\draw[line width=1.1pt] (1,3) circle (0.24);')
        L.append(r'\draw[line width=1.1pt,densely dashed] (3,4) circle (0.24);')
        L.append(r'\draw[line width=1.1pt,densely dashed,rounded corners=3pt] (2.28,0.78) rectangle (3.72,1.22);')
    else:
        L.append(r'\draw[line width=1.1pt] (1.5,2) circle (0.22);')
        L.append(r'\draw[line width=1.1pt,densely dashed] (3,1) circle (0.24);')
    L.append(r'\node[font=\small,anchor=north] at (%.1f,-0.35) {(%s) %s};'%(N/2,label,sub))
    L.append(r'\end{scope}')
    return L
out=[r'\begin{tikzpicture}[scale=0.92]',
 r'\tikzset{as/.style={circle,draw=black,inner sep=2.3pt},bs/.style={rectangle,draw=black!70,inner sep=1.9pt}}']
out+=panel('P',0,'a','three-colour state')
out+=panel('M',5.2,'b','two-colour state')
# key
x0=10.0
key=[(r'\node[as,fill=ColBlue!30] at (%.1f,3.9) {};',r'free colour (cost 0)',3.9),
     (r'\node[as,fill=ColGreen] at (%.1f,3.3) {};',r'middle colour ($c_{\mathrm{mid}}$)',3.3),
     (r'\node[as,fill=ColRed] at (%.1f,2.7) {};',r'expensive colour ($c_{\mathrm{exp}}$)',2.7)]
for n,t,y in key:
    out.append(n%x0); out.append(r'\node[font=\footnotesize,anchor=west] at (%.2f,%.1f) {%s};'%(x0+0.25,y,t))
out.append(r'\draw[line width=1.0pt,CairoOrange] (%.2f,2.1)--(%.2f,2.1);'%(x0-0.2,x0+0.2)); out.append(r'\node[font=\footnotesize,anchor=west] at (%.2f,2.1) {pairing bond, satisfied};'%(x0+0.25))
out.append(r'\draw[line width=1.6pt,black] (%.2f,1.5)--(%.2f,1.5);'%(x0-0.2,x0+0.2)); out.append(r'\node[font=\footnotesize,anchor=west] at (%.2f,1.5) {pairing bond, frustrated};'%(x0+0.25))
out.append(r'\draw[line width=1.1pt] (%.2f,0.9) circle (0.17);'%x0); out.append(r'\node[font=\footnotesize,anchor=west] at (%.2f,0.9) {excitation of kind (1)};'%(x0+0.25))
out.append(r'\draw[line width=1.1pt,densely dashed] (%.2f,0.3) circle (0.17);'%x0); out.append(r'\node[font=\footnotesize,anchor=west] at (%.2f,0.3) {excitation of kind (2)};'%(x0+0.25))
out.append(r'\end{tikzpicture}')
import sys; open(sys.argv[1],'w').write('\n'.join(out)+'\n')
