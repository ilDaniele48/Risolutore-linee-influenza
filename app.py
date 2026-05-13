import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

def solve_internal_forces(L, supports, target_type, target_val, target_pos):
    # Identifica tutti i nodi
    nodes = set([0.0, float(L)])
    for s in supports:
        nodes.add(float(s['x']))
    if target_type in ["Taglio", "Momento Flettente", "Rotazione"]:
        nodes.add(float(target_val))
    if target_type in ["Reazione Verticale", "Reazione Momento"]:
        nodes.add(float(target_pos))
    
    nodes = sorted(list(nodes))
    N = len(nodes) - 1 # numero di tratti
    
    x = sp.Symbol('x')
    EI = sp.Symbol('EI')
    
    # Crea coefficienti per ogni tratto
    # v_i(x) = A_i x^3 + B_i x^2 + C_i x + D_i
    coeffs = []
    V_funcs = []
    for i in range(N):
        A = sp.Symbol(f'A_{i}')
        B = sp.Symbol(f'B_{i}')
        C = sp.Symbol(f'C_{i}')
        D = sp.Symbol(f'D_{i}')
        coeffs.extend([A, B, C, D])
        
        v = A*x**3 + B*x**2 + C*x + D
        vp = sp.diff(v, x)
        vpp = sp.diff(vp, x)
        vppp = sp.diff(vpp, x)
        
        V_funcs.append({'v': v, 'vp': vp, 'vpp': vpp, 'vppp': vppp})
        
    equations = []
    
    def eval_expr(expr, x_val):
        return expr.subs(x, sp.nsimplify(x_val, tolerance=1e-5))
        
    for k, x_k in enumerate(nodes):
        supp_types = [s['type'] for s in supports if np.isclose(s['x'], x_k, atol=1e-5)]
        is_target = False
        
        if target_type in ["Taglio", "Momento Flettente", "Rotazione"] and np.isclose(x_k, target_val, atol=1e-5):
            is_target = True
        if target_type in ["Reazione Verticale", "Reazione Momento"] and np.isclose(x_k, target_pos, atol=1e-5):
            is_target = True

        if k == 0:
            vR = eval_expr(V_funcs[0]['v'], x_k)
            vpR = eval_expr(V_funcs[0]['vp'], x_k)
            vppR = eval_expr(V_funcs[0]['vpp'], x_k)
            vpppR = eval_expr(V_funcs[0]['vppp'], x_k)
            
            eqs_dict = {}
            if 'Incastro' in supp_types:
                eqs_dict = {'disp_R': sp.Eq(vR, 0), 'rot_R': sp.Eq(vpR, 0)}
            elif 'Appoggio' in supp_types:
                eqs_dict = {'disp_R': sp.Eq(vR, 0), 'mom_R': sp.Eq(vppR, 0)}
            elif 'Doppio Pendolo' in supp_types:
                eqs_dict = {'rot_R': sp.Eq(vpR, 0), 'shear_R': sp.Eq(vpppR, 0)}
            else:
                eqs_dict = {'mom_R': sp.Eq(vppR, 0), 'shear_R': sp.Eq(vpppR, 0)}
                
            if is_target:
                if target_type == "Reazione Verticale":
                    if 'disp_R' in eqs_dict: eqs_dict['disp_R'] = sp.Eq(vR, 1)
                elif target_type == "Reazione Momento":
                    if 'rot_R' in eqs_dict: eqs_dict['rot_R'] = sp.Eq(vpR, 1)
                    
            equations.extend(list(eqs_dict.values()))
            
        elif k == len(nodes) - 1:
            vL = eval_expr(V_funcs[-1]['v'], x_k)
            vpL = eval_expr(V_funcs[-1]['vp'], x_k)
            vppL = eval_expr(V_funcs[-1]['vpp'], x_k)
            vpppL = eval_expr(V_funcs[-1]['vppp'], x_k)
            
            eqs_dict = {}
            if 'Incastro' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'rot_L': sp.Eq(vpL, 0)}
            elif 'Appoggio' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'mom_L': sp.Eq(vppL, 0)}
            elif 'Doppio Pendolo' in supp_types:
                eqs_dict = {'rot_L': sp.Eq(vpL, 0), 'shear_L': sp.Eq(vpppL, 0)}
            else:
                eqs_dict = {'mom_L': sp.Eq(vppL, 0), 'shear_L': sp.Eq(vpppL, 0)}
                
            if is_target:
                if target_type == "Reazione Verticale":
                    if 'disp_L' in eqs_dict: eqs_dict['disp_L'] = sp.Eq(vL, 1)
                elif target_type == "Reazione Momento":
                    if 'rot_L' in eqs_dict: eqs_dict['rot_L'] = sp.Eq(vpL, 1)
                    
            equations.extend(list(eqs_dict.values()))
            
        else:
            vL = eval_expr(V_funcs[k-1]['v'], x_k)
            vpL = eval_expr(V_funcs[k-1]['vp'], x_k)
            vppL = eval_expr(V_funcs[k-1]['vpp'], x_k)
            vpppL = eval_expr(V_funcs[k-1]['vppp'], x_k)
            
            vR = eval_expr(V_funcs[k]['v'], x_k)
            vpR = eval_expr(V_funcs[k]['vp'], x_k)
            vppR = eval_expr(V_funcs[k]['vpp'], x_k)
            vpppR = eval_expr(V_funcs[k]['vppp'], x_k)
            
            eqs_dict = {}
            if 'Incastro' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'disp_R': sp.Eq(vR, 0), 'rot_L': sp.Eq(vpL, 0), 'rot_R': sp.Eq(vpR, 0)}
            elif 'Appoggio' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'disp_R': sp.Eq(vR, 0), 'rot_cont': sp.Eq(vpL, vpR), 'mom_cont': sp.Eq(vppL, vppR)}
            elif 'Cerniera Interna' in supp_types:
                eqs_dict = {'disp_cont': sp.Eq(vL, vR), 'mom_L': sp.Eq(vppL, 0), 'mom_R': sp.Eq(vppR, 0), 'shear_cont': sp.Eq(vpppL, vpppR)}
            elif 'Doppio Pendolo' in supp_types:
                eqs_dict = {'disp_cont': sp.Eq(vL, vR), 'rot_L': sp.Eq(vpL, 0), 'rot_R': sp.Eq(vpR, 0), 'shear_cont': sp.Eq(vpppL, vpppR)}
            else:
                eqs_dict = {'disp_cont': sp.Eq(vL, vR), 'rot_cont': sp.Eq(vpL, vpR), 'mom_cont': sp.Eq(vppL, vppR), 'shear_cont': sp.Eq(vpppL, vpppR)}
                
            if is_target:
                if target_type == "Taglio":
                    if 'disp_cont' in eqs_dict: eqs_dict['disp_cont'] = sp.Eq(vL - vR, 1)
                elif target_type == "Momento Flettente":
                    if 'rot_cont' in eqs_dict: eqs_dict['rot_cont'] = sp.Eq(vpL - vpR, 1)
                elif target_type == "Rotazione":
                    if 'mom_cont' in eqs_dict: eqs_dict['mom_cont'] = sp.Eq(vppL - vppR, -1/EI)
                elif target_type == "Reazione Verticale":
                    if 'disp_L' in eqs_dict: eqs_dict['disp_L'] = sp.Eq(vL, 1)
                    if 'disp_R' in eqs_dict: eqs_dict['disp_R'] = sp.Eq(vR, 1)
                elif target_type == "Reazione Momento":
                    if 'rot_L' in eqs_dict: eqs_dict['rot_L'] = sp.Eq(vpL, 1)
                    if 'rot_R' in eqs_dict: eqs_dict['rot_R'] = sp.Eq(vpR, 1)
                    
            equations.extend(list(eqs_dict.values()))
            
    solution = sp.solve(equations, coeffs)
    return solution, nodes, V_funcs, x, EI


def solve_deflection(L, supports, target_pos):
    # Identifica tutti i nodi
    nodes = set([0.0, float(L)])
    for s in supports:
        nodes.add(float(s['x']))
    nodes.add(float(target_pos))
    
    nodes = sorted(list(nodes))
    N = len(nodes) - 1 # numero di tratti
    
    x = sp.Symbol('x')
    EI = sp.Symbol('EI')
    
    # Crea coefficienti per ogni tratto
    # v_i(x) = A_i x^3 + B_i x^2 + C_i x + D_i
    coeffs = []
    V_funcs = []
    for i in range(N):
        A = sp.Symbol(f'A_{i}')
        B = sp.Symbol(f'B_{i}')
        C = sp.Symbol(f'C_{i}')
        D = sp.Symbol(f'D_{i}')
        coeffs.extend([A, B, C, D])
        
        v = A*x**3 + B*x**2 + C*x + D
        vp = sp.diff(v, x)
        vpp = sp.diff(vp, x)
        vppp = sp.diff(vpp, x)
        
        V_funcs.append({'v': v, 'vp': vp, 'vpp': vpp, 'vppp': vppp})
        
    equations = []
    
    def eval_expr(expr, x_val):
        return expr.subs(x, sp.nsimplify(x_val, tolerance=1e-5))
        
    for k, x_k in enumerate(nodes):
        supp_types = [s['type'] for s in supports if np.isclose(s['x'], x_k, atol=1e-5)]
        is_target = np.isclose(x_k, target_pos, atol=1e-5)
        
        if k == 0:
            vR = eval_expr(V_funcs[0]['v'], x_k)
            vpR = eval_expr(V_funcs[0]['vp'], x_k)
            vppR = eval_expr(V_funcs[0]['vpp'], x_k)
            vpppR = eval_expr(V_funcs[0]['vppp'], x_k)
            
            eqs_dict = {}
            if 'Incastro' in supp_types:
                eqs_dict = {'disp_R': sp.Eq(vR, 0), 'rot_R': sp.Eq(vpR, 0)}
            elif 'Appoggio' in supp_types:
                eqs_dict = {'disp_R': sp.Eq(vR, 0), 'mom_R': sp.Eq(vppR, 0)}
            elif 'Doppio Pendolo' in supp_types:
                eqs_dict = {'rot_R': sp.Eq(vpR, 0), 'shear_R': sp.Eq(vpppR, 0)}
            else:
                eqs_dict = {'mom_R': sp.Eq(vppR, 0), 'shear_R': sp.Eq(vpppR, 0)}
                
            if is_target:
                if 'shear_R' in eqs_dict: eqs_dict['shear_R'] = sp.Eq(vpppR, -1/EI)
                    
            equations.extend(list(eqs_dict.values()))
            
        elif k == len(nodes) - 1:
            vL = eval_expr(V_funcs[-1]['v'], x_k)
            vpL = eval_expr(V_funcs[-1]['vp'], x_k)
            vppL = eval_expr(V_funcs[-1]['vpp'], x_k)
            vpppL = eval_expr(V_funcs[-1]['vppp'], x_k)
            
            eqs_dict = {}
            if 'Incastro' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'rot_L': sp.Eq(vpL, 0)}
            elif 'Appoggio' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'mom_L': sp.Eq(vppL, 0)}
            elif 'Doppio Pendolo' in supp_types:
                eqs_dict = {'rot_L': sp.Eq(vpL, 0), 'shear_L': sp.Eq(vpppL, 0)}
            else:
                eqs_dict = {'mom_L': sp.Eq(vppL, 0), 'shear_L': sp.Eq(vpppL, 0)}
                
            if is_target:
                if 'shear_L' in eqs_dict: eqs_dict['shear_L'] = sp.Eq(vpppL, 1/EI)
                    
            equations.extend(list(eqs_dict.values()))
            
        else:
            vL = eval_expr(V_funcs[k-1]['v'], x_k)
            vpL = eval_expr(V_funcs[k-1]['vp'], x_k)
            vppL = eval_expr(V_funcs[k-1]['vpp'], x_k)
            vpppL = eval_expr(V_funcs[k-1]['vppp'], x_k)
            
            vR = eval_expr(V_funcs[k]['v'], x_k)
            vpR = eval_expr(V_funcs[k]['vp'], x_k)
            vppR = eval_expr(V_funcs[k]['vpp'], x_k)
            vpppR = eval_expr(V_funcs[k]['vppp'], x_k)
            
            eqs_dict = {}
            if 'Incastro' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'disp_R': sp.Eq(vR, 0), 'rot_L': sp.Eq(vpL, 0), 'rot_R': sp.Eq(vpR, 0)}
            elif 'Appoggio' in supp_types:
                eqs_dict = {'disp_L': sp.Eq(vL, 0), 'disp_R': sp.Eq(vR, 0), 'rot_cont': sp.Eq(vpL, vpR), 'mom_cont': sp.Eq(vppL, vppR)}
            elif 'Cerniera Interna' in supp_types:
                eqs_dict = {'disp_cont': sp.Eq(vL, vR), 'mom_L': sp.Eq(vppL, 0), 'mom_R': sp.Eq(vppR, 0), 'shear_cont': sp.Eq(vpppL, vpppR)}
            elif 'Doppio Pendolo' in supp_types:
                eqs_dict = {'disp_cont': sp.Eq(vL, vR), 'rot_L': sp.Eq(vpL, 0), 'rot_R': sp.Eq(vpR, 0), 'shear_cont': sp.Eq(vpppL, vpppR)}
            else:
                eqs_dict = {'disp_cont': sp.Eq(vL, vR), 'rot_cont': sp.Eq(vpL, vpR), 'mom_cont': sp.Eq(vppL, vppR), 'shear_cont': sp.Eq(vpppL, vpppR)}
                
            if is_target:
                if 'shear_cont' in eqs_dict: eqs_dict['shear_cont'] = sp.Eq(vpppL - vpppR, 1/EI)
                    
            equations.extend(list(eqs_dict.values()))
            
    solution = sp.solve(equations, coeffs)
    return solution, nodes, V_funcs, x, EI


# --- UI STREAMLIT ---

st.set_page_config(layout="wide", page_title="Linee di Influenza - Metodo Cinematico")

st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    h1 {
        color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

st.title("Calcolo Analitico Linee di Influenza")
st.markdown("Questa applicazione permette di calcolare in modo esatto le **Linee di Influenza** per travi continue risolvendo simbolicamente l'equazione della deformata tramite il **Teorema di Müller-Breslau (Metodo Cinematico)**.")

with st.sidebar:
    st.header("⚙️ Impostazioni Trave")
    L = st.number_input("Lunghezza totale (L)", min_value=1.0, value=10.0, step=1.0)

    st.header("🧱 Elementi e Vincoli")
    n_supports = st.number_input("Numero di elementi", min_value=1, max_value=15, value=2, step=1)

    supports = []
    for i in range(n_supports):
        with st.expander(f"Elemento {i+1}", expanded=True):
            pos = st.number_input(f"Posizione x", min_value=0.0, max_value=float(L), 
                                  value=float(i*L/(n_supports-1)) if n_supports>1 else 0.0, 
                                  step=0.1, key=f"pos_{i}")
            vtype = st.selectbox(f"Tipo", ["Appoggio (Cerniera/Carrello)", "Incastro", "Doppio Pendolo", "Cerniera Interna", "Sbalzo (Estremo Libero)"], key=f"type_{i}")
            
            mapped_type = vtype
            if 'Appoggio' in vtype: mapped_type = 'Appoggio'
            elif 'Sbalzo' in vtype: mapped_type = 'Sbalzo'
            supports.append({'x': pos, 'type': mapped_type, 'id': i+1})

    st.header("🎯 Caratteristica di Interesse")
    target_type = st.selectbox("Cosa vuoi calcolare per la Linea di Influenza?", ["Reazione Verticale", "Reazione Momento", "Taglio", "Momento Flettente", "Rotazione", "Abbassamento"])

    target_val = None
    target_pos = None
    
    if target_type in ["Reazione Verticale", "Reazione Momento"]:
        external_supports = [s for s in supports if s['type'] not in ['Cerniera Interna', 'Sbalzo']]
        if not external_supports:
            st.error("Nessun vincolo esterno inserito!")
            st.stop()
            
        support_options = {f"[{s['type']}] a x={s['x']}": s['id'] for s in external_supports}
        selected_support_label = st.selectbox("Seleziona il vincolo", list(support_options.keys()))
        target_val = support_options[selected_support_label]
        target_pos = next(s['x'] for s in supports if s['id'] == target_val)
    else:
        # Calcola i nodi distinti (estremità + appoggi)
        node_positions = set([0.0, float(L)])
        for s in supports:
            node_positions.add(float(s['x']))
        sorted_nodes = sorted(list(node_positions))
        
        # Determina le campate
        spans = []
        for i in range(len(sorted_nodes)-1):
            if sorted_nodes[i+1] > sorted_nodes[i] + 1e-5:
                spans.append((sorted_nodes[i], sorted_nodes[i+1]))
        
        location_method = st.radio("Metodo di scelta della sezione:", ["Inserimento Manuale", "Mezzeria di una Campata", "Sugli Appoggi / Nodi"])
        
        if location_method == "Inserimento Manuale":
            target_val = st.number_input("Posizione della sezione (x)", min_value=0.0, max_value=float(L), value=float(L/2), step=0.1)
        elif location_method == "Mezzeria di una Campata":
            if not spans:
                st.error("Nessuna campata trovata!")
                st.stop()
            span_options = {f"Campata {i+1} [{sp[0]:.2f} - {sp[1]:.2f}] (Mezzeria: {(sp[0]+sp[1])/2:.2f})": (sp[0]+sp[1])/2 for i, sp in enumerate(spans)}
            selected_span = st.selectbox("Seleziona la campata", list(span_options.keys()))
            target_val = span_options[selected_span]
        else: # Sugli Appoggi / Nodi
            node_options = {f"Nodo a x = {nx:.2f}": nx for nx in sorted_nodes}
            selected_node_label = st.selectbox("Seleziona il nodo/appoggio", list(node_options.keys()))
            selected_node = node_options[selected_node_label]
            
            if target_type == "Taglio":
                # Al taglio, il lato è importante a causa del salto in corrispondenza delle reazioni
                side = st.radio("Lato della sezione rispetto al nodo", ["Sezione infinitesimamente a Destra (+)", "Sezione infinitesimamente a Sinistra (-)"])
                delta = 1e-3
                if side == "Sezione infinitesimamente a Destra (+)" and selected_node < float(L):
                    target_val = selected_node + delta
                elif side == "Sezione infinitesimamente a Destra (+)" and selected_node >= float(L):
                    st.warning("Non esiste una sezione a destra dell'ultimo nodo. Calcolo a sinistra.")
                    target_val = selected_node - delta
                elif side == "Sezione infinitesimamente a Sinistra (-)" and selected_node > 0:
                    target_val = selected_node - delta
                else:
                    st.warning("Non esiste una sezione a sinistra del primo nodo. Calcolo a destra.")
                    target_val = selected_node + delta
            else:
                target_val = selected_node

x_coords = [s['x'] for s in supports]
if len(x_coords) != len(set(x_coords)):
    st.error("⚠️ Errore: Hai posizionato più elementi nella stessa coordinata x. Modifica le posizioni.")
    st.stop()

st.divider()

if st.button("Risolvi Trave (Metodo Cinematico)", type="primary"):
    with st.spinner("Risoluzione simbolica del sistema in corso..."):
        try:
            if target_type == "Abbassamento":
                sol, sym_nodes, V_funcs, sym_x, sym_EI = solve_deflection(L, supports, target_val)
            else:
                sol, sym_nodes, V_funcs, sym_x, sym_EI = solve_internal_forces(L, supports, target_type, target_val, target_pos)
            
            if not sol:
                st.error("Il sistema non ammette una soluzione univoca. La struttura potrebbe essere labile o iperdiodica mal vincolata.")
            else:
                st.success("Sistema risolto con successo!")
                
                st.markdown("### Equazioni della Linea di Influenza (Deformata)")
                st.markdown("Per il Teorema di Müller-Breslau, la linea di influenza corrisponde alla linea elastica della struttura in cui è stata applicata la distorsione duale unitaria.")
                
                plot_data = [] # Per il grafico matplotlib
                
                for i in range(len(sym_nodes)-1):
                    v_expr = V_funcs[i]['v'].subs(sol)
                    v_expr_simp = sp.simplify(v_expr)
                    
                    st.markdown(rf"**Tratto {i+1}: $x \in [{sym_nodes[i]:.2f}, {sym_nodes[i+1]:.2f}]$**")
                    st.latex(r"v(x) = " + sp.latex(v_expr_simp))
                    
                    # Salva dati per il plot
                    # Sostituiamo EI = 1 per permettere il plot numerico nel caso la funzione contenga EI
                    v_expr_num = v_expr_simp.subs(sym_EI, 1.0)
                    # Crea funzione lambdify per lo spostamento
                    v_func_num = sp.lambdify(sym_x, v_expr_num, modules=['numpy'])
                    
                    # Calcolo del momento M(x) = EI * v''(x) -> v''(x) per EI=1 (inversione convenzione del segno)
                    mom_expr_num = sp.diff(v_expr_simp, sym_x, 2).subs(sym_EI, 1.0)
                    mom_func_num = sp.lambdify(sym_x, mom_expr_num, modules=['numpy'])
                    
                    # X data for plot
                    x_vals = np.linspace(sym_nodes[i], sym_nodes[i+1], 100)
                    y_vals = v_func_num(x_vals)
                    # Se y_vals è uno scalare (es. tratto costante 0), trasforma in array
                    if np.isscalar(y_vals):
                        y_vals = np.full_like(x_vals, y_vals)
                        
                    y_mom_vals = mom_func_num(x_vals)
                    if np.isscalar(y_mom_vals):
                        y_mom_vals = np.full_like(x_vals, y_mom_vals)
                    
                    plot_data.append((x_vals, y_vals, y_mom_vals))
                    
                    # Calcolo punti di nullo
                    roots = sp.solve(v_expr_simp, sym_x)
                    valid_roots = [float(r) for r in roots if r.is_real and sym_nodes[i] - 1e-4 <= float(r) <= sym_nodes[i+1] + 1e-4]
                    if valid_roots:
                        roots_str = ", ".join([f"{r:.4f}" for r in sorted(list(set(valid_roots)))])
                        st.markdown(f"- *Punti di nullo:* $x = {roots_str}$")
                    
                    # Calcolo massimi/minimi locali
                    vp_expr = sp.diff(v_expr_simp, sym_x)
                    extrema = sp.solve(vp_expr, sym_x)
                    valid_extrema = [float(e) for e in extrema if e.is_real and sym_nodes[i] - 1e-4 <= float(e) <= sym_nodes[i+1] + 1e-4]
                    if valid_extrema:
                        ext_str = ", ".join([f"{e:.4f}" for e in sorted(list(set(valid_extrema)))])
                        st.markdown(f"- *Estremi locali in:* $x = {ext_str}$")
                        
                # --- Grafico Finale ---
                st.markdown("### Grafico Linea di Influenza")
                
                show_moment = target_type in ["Momento Flettente", "Abbassamento"]
                
                if show_moment:
                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
                    ax = ax1
                else:
                    fig, ax1 = plt.subplots(figsize=(12, 4))
                    ax = ax1
                
                def draw_supports(axis):
                    # Trave di base
                    axis.plot([0, L], [0, 0], color='#555555', lw=5, solid_capstyle='round', zorder=1)
                    # Disegno vincoli
                    for s in supports:
                        if s['type'] == 'Incastro':
                            rect = plt.Rectangle((s['x']-0.2, -0.4), 0.4, 0.4, facecolor='gray', edgecolor='black', zorder=2)
                            axis.add_patch(rect)
                        elif s['type'] == 'Appoggio':
                            axis.plot(s['x'], -0.2, marker='^', color='gray', markeredgecolor='black', markersize=14, zorder=2)
                        elif s['type'] == 'Doppio Pendolo':
                            axis.plot([s['x']-0.2, s['x']-0.2], [-0.5, 0.5], 'k-', lw=2, zorder=2)
                            axis.plot([s['x']+0.2, s['x']+0.2], [-0.5, 0.5], 'k-', lw=2, zorder=2)
                            rect = plt.Rectangle((s['x']-0.2, -0.15), 0.4, 0.3, facecolor='lightgray', edgecolor='black', zorder=3)
                            axis.add_patch(rect)
                        elif s['type'] == 'Cerniera Interna':
                            axis.plot(s['x'], 0, marker='o', color='white', markeredgecolor='black', markersize=12, zorder=4)

                draw_supports(ax)

                if target_type in ["Taglio", "Momento Flettente", "Rotazione", "Abbassamento"]:
                    ax.axvline(target_val, color='orange', linestyle='--', alpha=0.8, lw=2)
                    ax.plot(target_val, 0, marker='o', color='orange', markersize=8, zorder=5)
                elif target_type in ["Reazione Verticale", "Reazione Momento"]:
                    ax.plot(target_pos, 0, marker='o', color='orange', markersize=16, fillstyle='none', markeredgewidth=3, zorder=5)

                # Plot funzioni e raccolta valori per limiti/annotazioni
                all_y_vals = []
                for x_vals, y_vals, y_mom_vals in plot_data:
                    ax.plot(x_vals, y_vals, color='#1f77b4', lw=2.5)
                    ax.fill_between(x_vals, 0, y_vals, where=(y_vals>=0), facecolor='lightgreen', alpha=0.3, interpolate=True)
                    ax.fill_between(x_vals, 0, y_vals, where=(y_vals<=0), facecolor='lightcoral', alpha=0.3, interpolate=True)
                    all_y_vals.extend(y_vals)
                    
                ax.axhline(0, color='black', lw=1.5)
                if not show_moment:
                    ax.set_xlabel("Posizione $x$", fontsize=12)
                ax.set_ylabel(f"Valore Linea di Influenza (con EI=1)", fontsize=12)
                ax.set_title(f"Linea di Influenza - {target_type}", fontsize=14, pad=10)
                ax.grid(True, linestyle='--', alpha=0.6)
                ax.set_xlim(-0.05*L, 1.05*L)
                
                # Regola 1: Enfatizzazione curvatura (Margini dinamici)
                ax.set_aspect('auto')
                ax.margins(y=0.2)
                
                # Regola 2: Inversione asse Y per le fibre tese
                if target_type in ["Momento Flettente", "Rotazione"]:
                    ax.invert_yaxis()
                    
                # Regola 3: Simbolo grafico per la distorsione unitaria (Rotazione)
                if target_type == "Rotazione" and all_y_vals:
                    max_val_y = max(np.abs(all_y_vals)) if max(np.abs(all_y_vals)) != 0 else 1.0
                    # Dato che l'asse Y è invertito, mettiamo la freccia in alto o in basso a seconda del segno
                    ax.annotate('', xy=(target_val, 0), xytext=(target_val, -0.5 * max_val_y), 
                                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.5", color='red', lw=2.0, zorder=6))
                
                if show_moment:
                    draw_supports(ax2)
                    if target_type in ["Taglio", "Momento Flettente", "Rotazione", "Abbassamento"]:
                        ax2.axvline(target_val, color='orange', linestyle='--', alpha=0.8, lw=2)
                    
                    for x_vals, y_vals, y_mom_vals in plot_data:
                        ax2.plot(x_vals, y_mom_vals, color='#d62728', lw=2.5)
                        ax2.fill_between(x_vals, y_mom_vals, 0, color='gray', alpha=0.3)
                    
                    ax2.axhline(0, color='black', lw=1.5)
                    ax2.set_xlabel("Posizione $x$", fontsize=12)
                    ax2.set_ylabel("Momento $M(x)$", fontsize=12)
                    ax2.set_title("Diagramma del Momento Flettente $M(x)$ della Struttura Fittizia", fontsize=14, pad=10)
                    ax2.grid(True, linestyle='--', alpha=0.6)
                    ax2.invert_yaxis()  # Convenzione fibre tese
                    ax2.set_xlim(-0.05*L, 1.05*L)
                    ax2.set_aspect('auto')
                    ax2.margins(y=0.2)

                st.pyplot(fig)
                
        except Exception as e:
            st.error(f"Si è verificato un errore durante la risoluzione simbolica: {e}")
