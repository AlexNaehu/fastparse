# Label review 7: labels to double check

Eighth label review: every label of the test split checked one by one on zoomed tiles (Fable reviewers). **Flags only: nothing was changed.** 'flags' are individual labels to double check; 'patterns' are repeated convention questions (one decision each, all label ids listed); 'missing' are visible controls with no label.

- Screenshots checked: 150 (15299 labels)
- Individual flags: 338 major, 458 minor, on 139 screenshots
- Labels covered by a repeated pattern: 3501
- Machine-readable copy with every label's box: `data/labels/review8_flags.json`

Severity: **major** = wrong in a way that would mislead an evaluation (nothing there, bundles or splits elements, box mostly off, wrong type, wrong interactable, wrong text). minor = cosmetic.

## Individual flags by issue

| Issue | Major | Minor |
|---|---|---|
| box | 91 | 302 |
| type | 104 | 26 |
| text | 24 | 68 |
| fragment | 62 | 12 |
| caption | 2 | 40 |
| stray | 36 | 3 |
| interactable | 17 | 0 |
| grouped | 2 | 4 |
| other | 0 | 3 |

## Repeated patterns (one decision each)

| Pattern | Labels | Screenshots | What it is |
|---|---|---|---|
| `icon_as_button` | 2377 | 69 | Icon-only control typed button, link or menu instead of icon. |
| `disabled_interactable` | 296 | 41 | Greyed-out (disabled) control marked interactable. |
| `color_swatch_as_menu` | 120 | 1 | picture-only color swatches of the Line Color palette (and the Recent swatch 46) typed menu; same decision as icon_as_button (icon vs menu). Boxes and color-name captions are right. |
| `sidebar_tab_as_checkbox` | 107 | 20 | Icon-only sidebar tab buttons (LibreOffice) typed checkbox. |
| `nav_row_as_link` | 104 | 6 | sidebar tree-menu rows (12-27) and the Area/Donut pill tabs (33, 34) typed link; by the brief's types a tree row / tab is menu |
| `shortcut_not_in_text` | 82 | 14 | Menu row draws a shortcut (e.g. Ctrl+S) inside its box that text leaves out. |
| `control_boxed_as_text` | 52 | 5 | Control boxed around its words only, not its clickable shape, across a whole menu or list. |
| `tab_as_link_or_button` | 47 | 16 | Tabs typed link or button instead of menu. |
| `dropdown_button_as_menu` | 46 | 6 | new pattern: buttons that open a dropdown/flyout (document title, account, collapsed groups Paragraph/Editing, Styles, Sensitivity, Paste, Dictate, Orientation) are typed menu rather than button |
| `gnome_status_group` | 42 | 42 | GNOME top-right status area (network, volume, power) labeled as one box. |
| `avatar_as_icon` | 26 | 3 | attendee profile photos (36px round avatars) typed icon; they are pictures, so image would fit better |
| `button_styled_link` | 24 | 7 | Link drawn as a button (filled or outlined) typed link, or the reverse. |
| `emoji_not_in_text` | 16 | 2 | text box includes a leading emoji glyph (megaphone, building, wrench, raised-hand...) that the text string omits; either tighten the box to the words or it is fine as a convention (108 and 117 already exclude the emoji) |
| `link_box_full_row` | 13 | 2 | card title links boxed 416px wide (full card content width) while the link text is 100-200px wide; more than half of each box is empty card space - should hug the title text (or be the whole card if the card is the click target) |
| `clickable_image_not_interactable` | 13 | 2 | movie poster tiles in the 'Movies in Theaters' row are links on the live page but are labeled image / interactable=no; cannot be confirmed from pixels alone - owner's call |
| `gallery_first_column_loose_box` | 11 | 1 | first-column gallery thumbnails are boxed to the full 86 px cell height (left/top/bottom on the cell, right edge on the picture) while columns 2-3 are boxed tightly on the picture; pick one convention (114242 labels the same grid as full-cell `menu` items) |
| `link_text_duplicates_text_line` | 11 | 1 | author links carry the author name as text (e.g. 'Mike Bostock') while the same words are also in the text-line label next to them (e.g. 98 'Mike Bostock Nov 25'); as on link 15, the link should have empty text and the name as caption |
| `layer_button_not_interactable` | 11 | 1 | the round layer thumbnails of the right-hand layer menu (Weather radar, Satellite, Wind ... Altitude) are clickable layer switches but marked interactable=no |
| `gnome_topbar_text_not_interactable` | 10 | 6 | 'Activities' and the clock are clickable GNOME top-bar buttons but are only labeled as non-interactable text (no button label exists for them). |
| `icon_hit_area_box` | 10 | 3 | header icon boxes are the 96x96 padded hit area with no visible boundary around ~40px glyphs (dark mode, translations, GitHub) |
| `logo_as_icon` | 9 | 1 | the 70x70 repository logos on the result cards (PostgreSQL elephant, CircleCI, Kasm, Elestio, Ubuntu, CleanStart, ArtifactHub...) are typed icon; they are pictures like the python repo logo typed image in web_docker_hub_01 |
| `select_as_button` | 9 | 3 | native <select> dropdowns (language, version, theme) typed button; the brief puts combo boxes under input |
| `font_preview_sample_not_in_text` | 8 | 1 | font dropdown rows whose box also contains a drawn native-script sample (Bengali, Sinhala, Devanagari, Gujarati, Gurmukhi, Kannada) at the right that text omits; text has only the font name |
| `glyph_as_image` | 8 | 2 | the large faded pictograms in the four stat cards (bag, bars, user-plus, pie) are icon-font glyphs typed image; the same kind of glyph is typed icon elsewhere (47, 51, 56) |
| `palette_cell_box_inconsistent` | 8 | 1 | these shape-palette entries are boxed tight around the tiny drawing (e.g. 136 is 22x10 px, 141 is 33x7 px) while the other 37 palette entries are boxed as the full 76x72 clickable cell; pick one convention |
| `icon_as_image` | 8 | 1 | 48px pictographic card icons (captions literally say '... icon') typed image; icon would fit better |
| `input_boxed_as_inner_text_area` | 8 | 1 | each text field is boxed as the inner <input> area (e.g. 733,321-995,341) while the drawn field frame is ~13px wider on each side and ~8px taller top and bottom (e.g. 720,313-1008,349); box should be the visible rounded field |
| `nav_row_as_button` | 7 | 1 | sidebar navigation list rows (Home, Analytics, Clients, Tasks, Settings, About, Feedback) typed button; by the type list a list row is menu |
| `price_parts_split` | 6 | 1 | each price is one number drawn as small '$', large dollars, small raised cents ('$18 99', '$17 99') but is labeled as three text fragments; same kind of split as the '53' + '%' stat in web_adminlte_01/06 |
| `menubar_item_as_button` | 6 | 1 | File / Edit / View / Arrange / Extras / Help are menu-bar items, typed button; brief puts menu items under menu |
| `section_header_box_omits_arrow` | 6 | 1 | left-sidebar section header buttons (Scratchpad, In This Diagram, General, Misc, Advanced, Basic) are boxed from x=60, leaving out the disclosure triangle at x 30-50 that is part of the clickable header; the right-panel headers 61/67/71 do include theirs (minor) |

## Screenshots, most major flags first

| Screenshot | Labels | Major | Minor | In patterns |
|---|---|---|---|---|
| [ariaui_456_9e1a4e7d](#ariaui_456_9e1a4e7d) | 70 | 15 | 7 | 2 |
| [ariaui_285_6cbaa4bd](#ariaui_285_6cbaa4bd) | 86 | 15 | 4 | 17 |
| [ariaui_250_f68a365b](#ariaui_250_f68a365b) | 88 | 13 | 13 | 15 |
| [osatlas_20240912_150035](#osatlas_20240912_150035) | 148 | 13 | 5 | 96 |
| [gui360_word_1_11](#gui360_word_1_11) | 150 | 13 | 4 | 0 |
| [gui360_word_2_2](#gui360_word_2_2) | 171 | 9 | 4 | 72 |
| [gui360_word_1_175](#gui360_word_1_175) | 140 | 9 | 2 | 0 |
| [web_stripe_docs_02](#web_stripe_docs_02) | 158 | 9 | 1 | 0 |
| [osatlas_20240912_150056](#osatlas_20240912_150056) | 264 | 8 | 3 | 236 |
| [web_docker_hub_03](#web_docker_hub_03) | 94 | 8 | 2 | 0 |
| [gui360_word_1_22](#gui360_word_1_22) | 139 | 8 | 1 | 0 |
| [ariaui_552_c4ee309e](#ariaui_552_c4ee309e) | 87 | 7 | 13 | 3 |
| [gui360_word_1_1](#gui360_word_1_1) | 129 | 7 | 2 | 0 |
| [gui360_word_1_105](#gui360_word_1_105) | 123 | 7 | 1 | 0 |
| [web_windy_01](#web_windy_01) | 120 | 7 | 1 | 11 |
| [osatlas_20240911_213623](#osatlas_20240911_213623) | 126 | 6 | 6 | 71 |
| [osatlas_20240912_150208](#osatlas_20240912_150208) | 169 | 6 | 5 | 97 |
| [web_spotify_01](#web_spotify_01) | 106 | 5 | 9 | 0 |
| [ariaui_339_2bcb6431](#ariaui_339_2bcb6431) | 62 | 5 | 8 | 16 |
| [gui360_word_1_95](#gui360_word_1_95) | 141 | 5 | 5 | 47 |
| [osatlas_20240912_113754](#osatlas_20240912_113754) | 116 | 5 | 5 | 68 |
| [gui360_word_1_65](#gui360_word_1_65) | 170 | 5 | 4 | 48 |
| [gui360_word_2_147](#gui360_word_2_147) | 146 | 5 | 4 | 70 |
| [gui360_word_2_118](#gui360_word_2_118) | 145 | 5 | 3 | 73 |
| [gui360_word_2_161](#gui360_word_2_161) | 137 | 5 | 3 | 69 |
| [gui360_word_1_219](#gui360_word_1_219) | 120 | 5 | 2 | 0 |
| [gui360_word_1_161](#gui360_word_1_161) | 125 | 5 | 1 | 0 |
| [web_adminlte_01](#web_adminlte_01) | 136 | 5 | 0 | 24 |
| [web_tumblr_01](#web_tumblr_01) | 136 | 4 | 7 | 5 |
| [osatlas_20240912_143643](#osatlas_20240912_143643) | 189 | 4 | 5 | 131 |
| [web_mastodon_01](#web_mastodon_01) | 69 | 4 | 0 | 7 |
| [web_vue_docs_01](#web_vue_docs_01) | 146 | 4 | 0 | 0 |
| [osatlas_20240912_143825](#osatlas_20240912_143825) | 148 | 3 | 7 | 90 |
| [osatlas_20240912_113659](#osatlas_20240912_113659) | 128 | 3 | 5 | 93 |
| [osatlas_20240911_213602](#osatlas_20240911_213602) | 120 | 3 | 4 | 82 |
| [osatlas_20240912_150224](#osatlas_20240912_150224) | 140 | 3 | 4 | 86 |
| [osatlas_20240912_150233](#osatlas_20240912_150233) | 154 | 3 | 4 | 88 |
| [osatlas_20240911_213534](#osatlas_20240911_213534) | 132 | 3 | 2 | 75 |
| [web_adminlte_06](#web_adminlte_06) | 133 | 3 | 0 | 21 |
| [web_bootstrap_examples_05](#web_bootstrap_examples_05) | 53 | 3 | 0 | 0 |
| [web_draw_io_01](#web_draw_io_01) | 146 | 3 | 0 | 28 |
| [web_hugging_face_01](#web_hugging_face_01) | 218 | 3 | 0 | 1 |
| [web_hugging_face_03](#web_hugging_face_03) | 281 | 3 | 0 | 0 |
| [web_usps_01](#web_usps_01) | 77 | 2 | 10 | 1 |
| [ariaui_712_3f5f6191](#ariaui_712_3f5f6191) | 105 | 2 | 9 | 7 |
| [osatlas_20240912_114248](#osatlas_20240912_114248) | 137 | 2 | 6 | 104 |
| [osatlas_20240912_150155](#osatlas_20240912_150155) | 135 | 2 | 6 | 106 |
| [web_steam_store_02](#web_steam_store_02) | 84 | 2 | 6 | 7 |
| [web_apple_01](#web_apple_01) | 59 | 2 | 5 | 0 |
| [osatlas_20240911_213639](#osatlas_20240911_213639) | 127 | 2 | 4 | 68 |
| [osatlas_20240912_143815](#osatlas_20240912_143815) | 143 | 2 | 4 | 94 |
| [web_amazon_01](#web_amazon_01) | 173 | 2 | 4 | 10 |
| [web_mui_dashboard_01](#web_mui_dashboard_01) | 183 | 2 | 4 | 7 |
| [osatlas_20240911_171523](#osatlas_20240911_171523) | 130 | 2 | 3 | 74 |
| [web_docker_hub_04](#web_docker_hub_04) | 102 | 2 | 3 | 0 |
| [web_rust_docs_01](#web_rust_docs_01) | 95 | 2 | 3 | 2 |
| [web_home_depot_01](#web_home_depot_01) | 78 | 2 | 2 | 1 |
| [web_hugging_face_04](#web_hugging_face_04) | 226 | 2 | 2 | 9 |
| [web_adminlte_02](#web_adminlte_02) | 150 | 2 | 1 | 26 |
| [web_bing_01](#web_bing_01) | 64 | 2 | 1 | 0 |
| [web_desmos_02](#web_desmos_02) | 100 | 2 | 1 | 3 |
| [web_youtube_02](#web_youtube_02) | 79 | 2 | 1 | 5 |
| [web_bootstrap_examples_02](#web_bootstrap_examples_02) | 51 | 2 | 0 | 0 |
| [osatlas_20240912_143845](#osatlas_20240912_143845) | 141 | 1 | 12 | 102 |
| [web_kaggle_02](#web_kaggle_02) | 95 | 1 | 12 | 0 |
| [osatlas_20240911_213512](#osatlas_20240911_213512) | 127 | 1 | 11 | 75 |
| [ariaui_600_f43e7ace](#ariaui_600_f43e7ace) | 106 | 1 | 8 | 4 |
| [ariaui_259_cb5e5490](#ariaui_259_cb5e5490) | 68 | 1 | 7 | 16 |
| [ariaui_505_63f1c6ac](#ariaui_505_63f1c6ac) | 74 | 1 | 7 | 3 |
| [ariaui_513_cd4bb223](#ariaui_513_cd4bb223) | 37 | 1 | 7 | 2 |
| [osatlas_20240911_214641](#osatlas_20240911_214641) | 130 | 1 | 7 | 83 |
| [web_squarespace_01](#web_squarespace_01) | 49 | 1 | 7 | 0 |
| [web_kaggle_01](#web_kaggle_01) | 84 | 1 | 6 | 0 |
| [web_kaggle_03](#web_kaggle_03) | 87 | 1 | 6 | 0 |
| [web_rotten_tomatoes_01](#web_rotten_tomatoes_01) | 70 | 1 | 6 | 7 |
| [osatlas_20240912_114242](#osatlas_20240912_114242) | 139 | 1 | 5 | 76 |
| [osatlas_20240911_213645](#osatlas_20240911_213645) | 133 | 1 | 4 | 69 |
| [ariaui_260_c7760299](#ariaui_260_c7760299) | 66 | 1 | 3 | 15 |
| [osatlas_20240912_145425](#osatlas_20240912_145425) | 140 | 1 | 3 | 91 |
| [web_docker_hub_02](#web_docker_hub_02) | 205 | 1 | 3 | 9 |
| [web_meetup_01](#web_meetup_01) | 112 | 1 | 3 | 10 |
| [ariaui_250_396476b2](#ariaui_250_396476b2) | 47 | 1 | 2 | 17 |
| [osatlas_20240912_114101](#osatlas_20240912_114101) | 132 | 1 | 2 | 99 |
| [web_shields_io_01](#web_shields_io_01) | 43 | 1 | 2 | 0 |
| [osatlas_20240912_145821](#osatlas_20240912_145821) | 245 | 1 | 1 | 201 |
| [web_adminlte_03](#web_adminlte_03) | 141 | 1 | 1 | 18 |
| [web_apple_02](#web_apple_02) | 54 | 1 | 1 | 2 |
| [web_cloudflare_02](#web_cloudflare_02) | 93 | 1 | 1 | 4 |
| [web_adminlte_04](#web_adminlte_04) | 101 | 1 | 0 | 20 |
| [web_adminlte_05](#web_adminlte_05) | 141 | 1 | 0 | 19 |
| [web_airbnb_01](#web_airbnb_01) | 120 | 1 | 0 | 13 |
| [web_can_i_use_01](#web_can_i_use_01) | 143 | 1 | 0 | 5 |
| [web_hugging_face_02](#web_hugging_face_02) | 130 | 1 | 0 | 13 |
| [web_mailchimp_01](#web_mailchimp_01) | 43 | 1 | 0 | 0 |
| [web_pandora_01](#web_pandora_01) | 38 | 1 | 0 | 0 |
| [web_rust_docs_02](#web_rust_docs_02) | 88 | 1 | 0 | 4 |
| [web_wolfram_alpha_01](#web_wolfram_alpha_01) | 33 | 1 | 0 | 0 |
| [web_steam_store_01](#web_steam_store_01) | 47 | 0 | 6 | 0 |
| [web_arxiv_02](#web_arxiv_02) | 99 | 0 | 5 | 0 |
| [web_substack_01](#web_substack_01) | 105 | 0 | 5 | 11 |
| [web_usps_02](#web_usps_02) | 84 | 0 | 5 | 0 |
| [ariaui_270_c6a29c7a](#ariaui_270_c6a29c7a) | 46 | 0 | 4 | 16 |
| [osatlas_20240912_113734](#osatlas_20240912_113734) | 129 | 0 | 4 | 69 |
| [web_netlify_01](#web_netlify_01) | 85 | 0 | 4 | 5 |
| [ariaui_267_bc283581](#ariaui_267_bc283581) | 44 | 0 | 3 | 17 |
| [ariaui_397_57d06e34](#ariaui_397_57d06e34) | 56 | 0 | 3 | 19 |
| [web_costco_01](#web_costco_01) | 98 | 0 | 3 | 1 |
| [web_excalidraw_libraries_01](#web_excalidraw_libraries_01) | 34 | 0 | 3 | 0 |
| [web_flickr_01](#web_flickr_01) | 38 | 0 | 3 | 0 |
| [web_ghost_01](#web_ghost_01) | 45 | 0 | 3 | 0 |
| [web_gumroad_01](#web_gumroad_01) | 64 | 0 | 3 | 0 |
| [web_python_docs_01](#web_python_docs_01) | 82 | 0 | 3 | 4 |
| [web_stackblitz_01](#web_stackblitz_01) | 20 | 0 | 3 | 0 |
| [web_stripe_docs_03](#web_stripe_docs_03) | 115 | 0 | 3 | 0 |
| [web_zapier_01](#web_zapier_01) | 84 | 0 | 3 | 0 |
| [ariaui_266_c0876355](#ariaui_266_c0876355) | 20 | 0 | 2 | 15 |
| [ariaui_378_d0fda760](#ariaui_378_d0fda760) | 54 | 0 | 2 | 15 |
| [web_arxiv_01](#web_arxiv_01) | 113 | 0 | 2 | 0 |
| [web_cloudflare_01](#web_cloudflare_01) | 134 | 0 | 2 | 0 |
| [web_dribbble_01](#web_dribbble_01) | 109 | 0 | 2 | 0 |
| [web_microsoft_01](#web_microsoft_01) | 94 | 0 | 2 | 16 |
| [web_mui_dashboard_03](#web_mui_dashboard_03) | 38 | 0 | 2 | 0 |
| [web_shopify_01](#web_shopify_01) | 21 | 0 | 2 | 0 |
| [web_stripe_docs_01](#web_stripe_docs_01) | 113 | 0 | 2 | 5 |
| [web_yahoo_finance_01](#web_yahoo_finance_01) | 163 | 0 | 2 | 1 |
| [web_asana_01](#web_asana_01) | 40 | 0 | 1 | 2 |
| [web_bootstrap_examples_03](#web_bootstrap_examples_03) | 104 | 0 | 1 | 1 |
| [web_bootstrap_examples_06](#web_bootstrap_examples_06) | 25 | 0 | 1 | 0 |
| [web_desmos_01](#web_desmos_01) | 57 | 0 | 1 | 6 |
| [web_docker_hub_01](#web_docker_hub_01) | 88 | 0 | 1 | 2 |
| [web_engadget_01](#web_engadget_01) | 75 | 0 | 1 | 0 |
| [web_glitch_01](#web_glitch_01) | 32 | 0 | 1 | 0 |
| [web_grubhub_01](#web_grubhub_01) | 14 | 0 | 1 | 0 |
| [web_mui_dashboard_02](#web_mui_dashboard_02) | 65 | 0 | 1 | 8 |
| [web_netlify_02](#web_netlify_02) | 19 | 0 | 1 | 0 |
| [web_penpot_01](#web_penpot_01) | 55 | 0 | 1 | 4 |
| [web_python_docs_03](#web_python_docs_03) | 200 | 0 | 1 | 3 |
| [web_rust_playground_01](#web_rust_playground_01) | 30 | 0 | 1 | 0 |
| [web_youtube_01](#web_youtube_01) | 46 | 0 | 1 | 0 |
| [web_bootstrap_examples_01](#web_bootstrap_examples_01) | 73 | 0 | 0 | 0 |
| [web_bootstrap_examples_04](#web_bootstrap_examples_04) | 42 | 0 | 0 | 2 |
| [web_cdc_01](#web_cdc_01) | 26 | 0 | 0 | 0 |
| [web_clickup_01](#web_clickup_01) | 70 | 0 | 0 | 0 |
| [web_microsoft_02](#web_microsoft_02) | 62 | 0 | 0 | 8 |
| [web_observable_01](#web_observable_01) | 131 | 0 | 0 | 16 |
| [web_photopea_01](#web_photopea_01) | 25 | 0 | 0 | 0 |
| [web_pinterest_01](#web_pinterest_01) | 21 | 0 | 0 | 0 |
| [web_python_docs_02](#web_python_docs_02) | 90 | 0 | 0 | 4 |
| [web_react_docs_01](#web_react_docs_01) | 64 | 0 | 0 | 4 |
| [web_react_docs_02](#web_react_docs_02) | 99 | 0 | 0 | 4 |

## ariaui_456_9e1a4e7d

LibreOffice · 70 labels · Dialog body and menu bar are well labeled, but all 13 dialog tabs are typed button with text-only boxes, the infobar text is typed input, and the whole toolbar/sidebar/window-control layer is unlabeled. Greyed (disabled) controls 43, 47, 48, 49 are marked interactable yes - not flagged, owner's convention.

**Major (15)**

- `#15` input "Help us make LibreOffice even better!" - **type**: infobar message 'Help us make LibreOffice even better!' is a static text line, not an input: should be type text, interactable no, box on the glyphs only (about 41,180,292,196) instead of the 1680px-wide strip
- `#28` button "Position" - **type**: 'Position' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#29` button "Highlighting" - **type**: 'Highlighting' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#30` button "Tabs" - **type**: 'Tabs' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#31` button "Drop Caps" - **type**: 'Drop Caps' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#32` button "Area" - **type**: 'Area' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#33` button "Transparency" - **type**: 'Transparency' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#34` button "Borders" - **type**: 'Borders' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#35` button "Outline & List" - **type**: 'Outline & List' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#36` button "Organizer" - **type**: 'Organizer' is the selected dialog tab, not a button: type should be menu (box is fine, it is the full tab)
- `#37` button "Indents & Spacing" - **type**: 'Indents & Spacing' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#38` button "Alignment" - **type**: 'Alignment' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#39` button "Text Flow" - **type**: 'Text Flow' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#40` button "Font" - **type**: 'Font' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab
- `#41` button "Font Effects" - **type**: 'Font Effects' is a dialog tab, not a button: type should be menu; box also hugs the words only instead of the whole tab

**Minor (7)**

- `#13` other "Vertical scroll bar" - **box**: vertical scroll bar box starts at y=182 inside the blue infobar (overlapping its close X); the scroll bar really starts below the infobar at about y=207
- `#17` input "Default Paragraph Styl" - **box**: paragraph-style combo box: box stops at x=170 and leaves out the drop-down arrow half of the control (combo runs to about x=205)
- `#18` input "Liberation Serif" - **box**: font-name combo box: box stops at x=465 and leaves out the drop-down arrow part (combo runs to about x=500)
- `#19` input "12 pt" - **box**: font-size combo box: box stops at x=574 and leaves out the drop-down arrow part (combo runs to about x=610)
- `#42` icon "close dialog" - **box**: box is only the 8x8 X glyph; the round dialog close button is about 22px across (roughly 1360,232,1382,254)
- `#65` text "100%" - **box**: box starts at x=1886 and cuts off the leading '1' of '100%' (x1 should be about 1880)
- `#66` text "0 words, 0 characters" - **box**: box starts at 'words' and cuts off the leading '0' of '0 words, 0 characters' (x1 should be about 322, not 332)

**Patterns**

- `gnome_status_group` (1): #1
- `icon_as_button` (1): #14

**No label at all**

- every button of the Standard and Formatting toolbars (New, Open, Save, Export PDF, Print, Undo, Bold, Italic, Underline, alignment, lists ...) - none is labeled
- window controls of the Writer window: minimize, maximize, close (top right, y about 45) and the document close X below them
- infobar close X at about (1858,187) and the blue info icon at its left end
- sidebar deck icons on the right edge (Properties, Styles, Gallery, Navigator, Page, Style Inspector)
- status-bar zoom slider with - / + buttons and the three view-layout icons (bottom right); also the Activities button and clock button have only text labels, no clickable label

## ariaui_285_6cbaa4bd

Firefox · 86 labels · Open application menu is fully covered with correct texts and shortcuts, but all 15 menu rows are typed button; plus the systematic toolbar typing, grouped status icons and two shifted boxes.

**Major (15)**

- `#2` button "New tab" - **type**: application-menu row 'New tab' typed button; menu items should be type menu
- `#3` button "New window" - **type**: application-menu row 'New window' typed button; menu items should be type menu
- `#4` button "New private window" - **type**: application-menu row 'New private window' typed button; menu items should be type menu
- `#5` button "Bookmarks" - **type**: application-menu row 'Bookmarks' typed button; menu items should be type menu
- `#6` button "History" - **type**: application-menu row 'History' typed button; menu items should be type menu
- `#7` button "Downloads" - **type**: application-menu row 'Downloads' typed button; menu items should be type menu
- `#8` button "Passwords" - **type**: application-menu row 'Passwords' typed button; menu items should be type menu
- `#9` button "Add-ons and themes" - **type**: application-menu row 'Add-ons and themes' typed button; menu items should be type menu
- `#10` button "Print…" - **type**: application-menu row 'Print…' typed button; menu items should be type menu
- `#11` button "Save page as…" - **type**: application-menu row 'Save page as…' typed button; menu items should be type menu
- `#12` button "Find in page…" - **type**: application-menu row 'Find in page…' typed button; menu items should be type menu
- `#16` button "Settings" - **type**: application-menu row 'Settings' typed button; menu items should be type menu
- `#17` button "More tools" - **type**: application-menu row 'More tools' typed button; menu items should be type menu
- `#18` button "Help" - **type**: application-menu row 'Help' typed button; menu items should be type menu
- `#19` button "Quit" - **type**: application-menu row 'Quit' typed button; menu items should be type menu

**Minor (4)**

- `#32` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#47` input "Search with Google or enter address" - **box**: input box starts at y=563 but the white search field starts at y~546 (field is about 600,546,1320,598); top third of the field is outside the box
- `#48` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 41
- `#85` text "Import bookmarks..." - **box**: text box is shifted ~15px left (14,119,157,134): it covers the import icon and cuts off the trailing ellipsis; glyphs span about 33-169

**Patterns**

- `gnome_status_group` (1): #42
- `icon_as_button` (15): #13, #14, #15, #20, #21, #22, #23, #24, #25, #26, #27, #29, #30, #31, #32
- `tab_as_link_or_button` (1): #43

**No label at all**

- Firefox logo + wordmark image in the page centre (~845,416,1076,498), labelled in sibling screenshots but not here
- Google 'G' logo inside the new-tab search box (~620,563,638,581)
- Firefox favicon on the New Tab tab (~55,41,71,57)

## ariaui_250_f68a365b

Firefox · 88 labels · Texts are accurate; boxes inherited from layout widths are far wider than the glyphs/controls (headings, nav texts, checkbox rows), and icon-only buttons and tabs are typed button.

**Major (13)**

- `#16` text "General" - **box**: text box is 70-268 wide but the glyphs 'General' end at x~136; box should hug the word
- `#18` text "Home" - **box**: text box is 70-268 wide but the glyphs 'Home' end at x~122
- `#20` text "Search" - **box**: text box is 70-268 wide but the glyphs 'Search' end at x~127
- `#24` text "Sync" - **box**: text box is 70-268 wide but the glyphs 'Sync' end at x~112
- `#26` text "Firefox Labs" - **box**: text box is 70-268 wide but the glyphs 'Firefox Labs' end at x~167
- `#35` text "Startup" - **box**: heading box spans the whole column (308-972) but the glyphs 'Startup' end at x~369
- `#36` checkbox "Open previous windows and tabs" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~556
- `#40` text "Import Browser Data" - **box**: heading box spans the whole column (308-972) but the glyphs 'Import Browser Data' end at x~477
- `#43` text "Tabs" - **box**: heading box spans the whole column (308-972) but the glyphs 'Tabs' end at x~345
- `#45` checkbox "Open links in tabs instead of new windows" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~620
- `#47` checkbox "Confirm before closing multiple tabs" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~580
- `#48` checkbox "Confirm before quitting with Ctrl+Q" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~576
- `#51` text "Website appearance" - **box**: heading box spans the whole column (308-972) but the glyphs 'Website appearance' end at x~472

**Minor (13)**

- `#14` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#22` text "Privacy & Security" - **box**: text box is 70-268 wide but the glyphs 'Privacy & Security' end at x~208
- `#28` text "More from Mozilla" - **box**: text box is 70-268 wide but the glyphs 'More from Mozilla' end at x~212
- `#30` text "Extensions & Themes" - **box**: text box is 78-275 wide but the glyphs 'Extensions & Themes' end at x~208
- `#32` text "Firefox Support" - **box**: text box is 78-275 wide but the glyphs 'Firefox Support' end at x~174
- `#33` input "Find in Settings" - **box**: box is only the inner text area (769,135,963,160); the visible search field with its magnifier spans about 741,131,972,164
- `#37` checkbox "Always check if Firefox is your default browser" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~647
- `#38` text "Firefox is not your default browser" - **box**: box starts at the sad-face icon (332) and runs to the button (822); the glyphs 'Firefox is not your default browser' span only about 360-608
- `#41` text "Import bookmarks, passwords, history, and autofill data into Firefox." - **box**: box runs to x=822 but the sentence ends at about x=771
- `#44` checkbox "Ctrl+Tab cycles through tabs in recently used order" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~678
- `#46` checkbox "When you open a link, image or media in a new tab, switch to it immediately" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~845
- `#49` checkbox "Show an image preview when you hover on a tab" - **box**: checkbox box spans the whole column (308-972); the checkbox plus its label end at x~661
- `#64` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 56

**Patterns**

- `gnome_status_group` (1): #57
- `icon_as_button` (12): #0, #1, #2, #3, #4, #5, #6, #10, #11, #12, #13, #14
- `tab_as_link_or_button` (2): #58, #59

**No label at all**

- notification bell icon in the top bar right of the clock (~1010,5,1032,22)
- sad-face status icon left of 'Firefox is not your default browser' (~333,345,352,364)
- clock/date menu button: only a non-interactable text label 87 exists for the clickable clock

## osatlas_20240912_150035

LibreOffice · 148 labels · Open Shape menu is well labeled except two rows boxed as text, but 8 toolbar buttons hidden under it were kept; status-bar size text is split in two. Drawing-toolbar buttons mix full-button boxes (47, 34, 105) with glyph-tight boxes (106-117).

**Major (13)**

- `#1` button "Copy" - **stray**: Copy toolbar button (364,91,397,126) is covered by the open Shape menu (menu spans x 374-684 from y 89); only a ~10px sliver remains
- `#2` button "Helplines While Moving" - **stray**: Helplines While Moving toolbar button is fully covered by the open Shape menu
- `#6` button "Clone" - **stray**: Clone toolbar button is fully covered by the open Shape menu
- `#31` button "Redo" - **stray**: Redo toolbar button is fully covered by the open Shape menu
- `#44` button "Undo" - **stray**: Undo toolbar button is fully covered by the open Shape menu
- `#51` button "Zoom & Pan" - **stray**: Zoom & Pan toolbar button (652-685) is covered by the open Shape menu, whose right edge is at x~685
- `#77` button "Paste" - **stray**: Paste toolbar button is fully covered by the open Shape menu (Line row)
- `#97` button "Grid" - **stray**: Grid toolbar button is fully covered by the open Shape menu
- `#102` menu "Line" - **box**: Shape > Line menu row boxed around the check mark and word only (382,96,431,107); the row is 374,89,684,114 like its siblings
- `#103` menu "Ellipse" - **box**: Shape > Ellipse menu row boxed around the word only (404,145,447,160); the row is 374,139,684,164 like its siblings
- `#121` button "Activities" - **box**: Activities is typed button but boxed around its glyphs only (12,8,74,19); the button is about 0,0,86,27 (other screenshots label this as a plain text line)
- `#139` text "0.00" - **fragment**: second half of the same "0.00 x 0.00" status-bar text line; merge with 144
- `#144` text "0.00" - **fragment**: status-bar size readout is one text line "0.00 x 0.00"; this label holds only the first "0.00" (the x is unlabeled); should be one label 1935,1426,1995,1435

**Minor (5)**

- `#11` menu ":1.21/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.21/StatusNotifierItem), not a description of the keyboard tray icon
- `#15` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.72/StatusNotifierItem), not a description of the blue shield tray icon
- `#100` menu "Insert" - **box**: Insert menu-bar item box (204,71,259,89) is shorter than its siblings (y 64-89)
- `#101` menu "Help" - **box**: Help menu-bar item box (553,70,600,89) is shorter than its siblings (y 64-89)
- `#137` text "Default" - **box**: status-bar Default text box starts ~9px left of the glyphs (904 vs ~913)

**Patterns**

- `disabled_interactable` (29): #4, #18, #19, #23, #24, #26, #29, #37, #38, #41, #43, #45, #46, #53, #55, #59, #62, #63, #71, #72, #75, #76, #78, #83, #88, #89, #92, #94, #95
- `gnome_status_group` (1): #73
- `icon_as_button` (54): #0, #5, #11, #13, #14, #15, #16, #19, #22, #25, #28, #32, #33, #34, #35, #38, #41, #42, #45, #47, #52, #53, #54, #59, #60, #63, #67, #68, #70, #75, #76, #80, #82, #88, #91, #92, #93, #94, #99, #104, #105, #106, #107, #108, #109, #110, #111, #112, #113, #114, #115, #116, #117, #120
- `shortcut_not_in_text` (7): #4, #18, #26, #62, #71, #72, #78
- `sidebar_tab_as_checkbox` (5): #48, #50, #64, #65, #90

**No label at all**

- LibreOffice Writer dock icon (about 0,301,72,369)
- Help dock icon (about 0,438,72,505)
- expander arrow of the sidebar Page section header (about 2163,165,2180,182)
- status-bar zoom slider with - and + buttons and the fit-page icon (about 2350-2500, 1420-1440)
- Pages-pane collapse handle (grey bar with arrow, about 314,736,322,810)

## gui360_word_1_11

Word · 150 labels · Ribbon, document lines and status bar are accurate; the comment pane is the weak spot (item box 74 cut short, read-only bodies and Reply field mistyped, boxes overshooting the clipped pane to x=1040) plus the systematic search/AutoSave/zoom-slider/scrollbar/header errors. Dropdown buttons typed 'menu' left unflagged as a convention; cut/copy icons (92,93) are greyed out but interactable=yes.

**Major (13)**

- `#1` menu "Search" - **type**: title-bar Search box is a text field; type should be input, not menu
- `#66` button "AutoSave" - **type**: AutoSave control is a toggle switch (AutoSave + Off pill); type should be checkbox, not button
- `#69` input "Header -Section 1-" - **stray**: 'Header -Section 1-' covers only blank white page margin; nothing distinct is drawn there (it is just the top of the page that label 71 continues)
- `#72` menu  - **type**: comment-bubble glyph in the page margin is an icon button, not a menu item; type should be icon
- `#74` menu  - **box**: comment item box (830,376,1040,442) covers only the comment body (same area as 75) and leaves out the comment's avatar/author rows at y 336-372; it also runs to x=1040, past the visible pane edge (~1015) and the window edge
- `#75` input "Comment Content" - **type**: posted comment body is read-only text (its lines are already labels 134-136), not an input field; box also runs to x=1040, ~25px past the visible clip at ~1015
- `#78` input "Comment Content" - **type**: posted reply body 'OK' is read-only text (already label 139), not an input field; box also runs to x=1040 past the visible clip
- `#79` button "Reply" - **type**: 'Reply' is a bordered text field with placeholder text, type should be input not button; box also runs to x=1040 past the visible clip at ~1015
- `#80` other  - **stray**: no vertical scrollbar is drawn at 1015-1032 (auto-hidden); the strip is uniform empty gray
- `#81` other  - **stray**: no horizontal scrollbar is drawn at y 689-706 (no thumb or arrows); the strip is uniform empty gray
- `#87` button "Zoom Out" - **fragment**: left half of the zoom slider track labeled as a 'Zoom Out' button (duplicate caption of 86); the slider 871-971 should be one 'other' label
- `#88` button "Zoom In" - **fragment**: right half of the zoom slider track labeled as a 'Zoom In' button (duplicate caption of 89); belongs to one slider label, thumb at 917-922 is uncovered
- `#94` button "Text Predictions: On" - **box**: status-bar button boxed around its words only (300,714,402,722); siblings 82/83/85 use the full button 707-728 plus a separate text label

**Minor (4)**

- `#18` input "Mode" - **type**: 'Editing' mode switcher is a dropdown button (pencil + Editing + chevron), not a text field/combo; button or menu like the other dropdowns
- `#73` button "Jian Mu (FESCO Adecco Human Resources)" - **text**: avatar circle draws the initials 'JM' but text is empty
- `#76` menu  - **box**: reply item box runs to x=1040 (image edge), past the visible pane clip at ~1015 and the window edge at 1032
- `#77` button "Jian Mu (FESCO Adecco Human Resources)" - **text**: avatar circle draws the initials 'JM' but text is empty

**No label at all**

- status-bar word count button '754 characters' (only its text 128 is labeled)
- zoom slider as a whole / its thumb at ~917-922,707-728
- 4th (faded) line of the first comment 'based approaches, modern AI i...' at ~852,425,1015,437 has no text label

## gui360_word_2_2

Word · 171 labels · Ribbon accurate; besides the systematic Word-chrome errors (phantom scrollbars, split zoom slider, AutoSave type), two table lines are split into two text labels each.

**Major (9)**

- `#0` button "AutoSave" - **type**: AutoSave is a toggle switch (shown Off); should be type checkbox, not button
- `#85` other  - **stray**: vertical scroll bar label on a blank gutter: the strip 1015-1032 x 210-689 is one flat colour, no track, thumb or arrows drawn
- `#86` other  - **stray**: horizontal scroll bar label on a blank gutter: the strip 32-1015 x 689-706 is one flat colour, no track, thumb or arrows drawn
- `#94` button "Zoom Out" - **fragment**: this is the left half of the zoom slider track (minus button is 93), typed button 'Zoom Out'; the slider (871-971, incl. thumb at 921-926) should be one `other` label
- `#95` button "Zoom In" - **fragment**: this is the right half of the zoom slider track (plus button is 96), typed button 'Zoom In'; belongs to one slider label with 94
- `#160` text "Chatbots," - **fragment**: the table line reads 'Chatbots, machine' as one text line; it is split into 160 'Chatbots,' and 170 'machine' (every other line in the table is one label)
- `#161` text "understand, interpret," - **fragment**: the table line reads 'understand, interpret, and' as one text line; it is split into 161 'understand, interpret,' and 167 'and'
- `#167` text "and" - **fragment**: last word of the single line 'understand, interpret, and' (see 161)
- `#170` text "machine" - **fragment**: second half of the single line 'Chatbots, machine' (see 160)

**Minor (4)**

- `#10` button "File Tab" - **type**: File is a ribbon tab like Home/Insert (typed menu) but is typed button
- `#104` button "Text Predictions: On" - **box**: status-bar button 'Text Predictions: On' is boxed around its words only (400,714,502,722); the other status-bar buttons are boxed full height (y 707-728) with a separate text label inside
- `#158` text "Computer Vision" - **box**: 'Computer Vision' box (176,658,305,678) is loose: starts 4 px left of the glyphs and reaches up to the cell border
- `#164` text "Facial recognition," - **box**: 'Facial recognition,' box (717,657,854,678) is loose: starts 6 px left of the glyphs and includes the cell border line above

**Patterns**

- `disabled_interactable` (2): #99, #100
- `dropdown_button_as_menu` (6): #4, #6, #28, #77, #79, #81
- `icon_as_button` (64): #1, #2, #3, #5, #7, #8, #9, #24, #25, #26, #27, #29, #30, #32, #34, #35, #36, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #48, #49, #50, #51, #52, #53, #54, #55, #56, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72, #73, #74, #75, #76, #78, #80, #84, #89, #91, #93, #96

**No label at all**

- status-bar word-count button around '187 words' (about 151,707,226,728); only its text line is labeled
- zoom slider as a single control (about 871,707,971,728)
- table move handle icon at the table's top-left corner (about 154,330,168,344)
- ruler tab-selector button at the left end of the horizontal ruler (about 12,190,26,204)
- account avatar circle 'AL' (about 852,20,876,44)

## gui360_word_1_175

Word · 140 labels · Dark-mode document; all body text lines read correctly. Errors: the systematic search/AutoSave/zoom-slider/scrollbar/header ones, the text-only Text Predictions box, and two underlined-text runs labeled as links. Dropdown buttons typed 'menu' left unflagged as a convention.

**Major (9)**

- `#1` menu "Search" - **type**: title-bar Search box is a text field; type should be input, not menu
- `#65` button "AutoSave" - **type**: AutoSave control is a toggle switch (AutoSave + Off pill); type should be checkbox, not button
- `#68` input "Header -Section 1-" - **stray**: 'Header -Section 1-' covers only blank page margin; nothing distinct is drawn there (it is just the top of the page that label 69 continues)
- `#71` other  - **stray**: no scrollbar is drawn at 1015-1032 (auto-hidden); the strip is uniform empty dark background
- `#78` button "Zoom Out" - **fragment**: left half of the zoom slider track labeled as a 'Zoom Out' button (duplicate caption of 77); the slider 871-971 should be one 'other' label
- `#79` button "Zoom In" - **fragment**: right half of the zoom slider track labeled as a 'Zoom In' button (duplicate caption of 80); belongs to one slider label, thumb at 917-922 is uncovered
- `#116` button "Text Predictions: On" - **box**: status-bar button boxed around its words only (355,714,457,722); siblings 72/73/74/76 use the full button 707-728 plus a separate text label
- `#117` link "artificial" - **type**: 'artificial' is plain underlined body text in the normal text color (the real hyperlink 70 is drawn in link color), so it looks like underline formatting, not a clickable link; words already covered by text line 137
- `#118` link "intelligence, computer science, robotics, economics, and philosophy" - **type**: 'intelligence, ... and philosophy' is plain underlined body text in the normal text color, not a visible hyperlink (compare link 70); words already covered by text line 138

**Minor (2)**

- `#17` input "Mode" - **type**: 'Editing' mode switcher is a dropdown button (pencil + Editing + chevron), not a text field/combo; button or menu like the other dropdowns
- `#70` link "artificial intelligence (AI)" - **text**: link carries text 'artificial intelligence (AI)' although the same words are already text of line 124; should be caption only, as on links 117/118

**No label at all**

- status-bar word count button '7089 characters' (only its text 134 is labeled)
- zoom slider as a whole / its thumb at ~917-922,707-728

## web_stripe_docs_02

Stripe Docs · 158 labels · Dense page labeled well overall (wrapped inline links, code lines, language buttons all correct); errors are concentrated in the v2 sidebar rows, the helpful-feedback line and one split body line.

**Major (9)**

- `#1` icon  - **type**: this is the light/dark theme toggle switch (sun knob on a pill track), not an icon; type should be checkbox (switch)
- `#16` link "Accountsv2" - **text**: sidebar row link carries text "Accountsv2" (DOM concatenation, not what is drawn) while text label 90 already has "Accounts v2"; text should be empty with the name in caption like rows 4-15 and 21-26
- `#17` link "Account Linksv2" - **text**: link text "Account Linksv2" is a DOM concatenation and duplicates text label 91 ("Account Links v2"); should be empty text with caption
- `#18` link "Account Tokensv2" - **text**: link text "Account Tokensv2" is a DOM concatenation and duplicates text label 92 ("Account Tokens v2"); should be empty text with caption
- `#19` link "US Bank Accountsv2" - **text**: link text "US Bank Accountsv2" is a DOM concatenation and duplicates text label 93 ("US Bank Accounts v2"); should be empty text with caption
- `#20` link "GB Bank Accountsv2" - **text**: link text "GB Bank Accountsv2" is a DOM concatenation and duplicates text label 94 ("GB Bank Accounts v2"); should be empty text with caption
- `#110` text "Was this section helpful? Yes No" - **grouped**: text box bundles the question with the two separate buttons: text "Was this section helpful? Yes No" repeats the words carried by buttons 43 and 44; should be "Was this section helpful?" ending near x=1000
- `#112` text "Test mode secret keys start with" - **fragment**: first half of one text line; the line "Test mode secret keys start with sk_test_ and have unrestricted access to" is split at the inline code chip into labels 112 and 113; should be one label 672,1761-1652,1795
- `#113` text "sk_test_ and have unrestricted access to" - **fragment**: second half of the same text line as label 112 (split at the inline code "sk_test_"); merge into one line label

**Minor (1)**

- `#0` link  - **text**: logo link draws the wordmark "stripe API" but has neither text nor caption, and no text label covers it


## osatlas_20240912_150056

LibreOffice · 264 labels · Shapes deck is labeled cell by cell with correct captions; real errors are three glyph-tight cells, two status-bar text lines split in halves, and the Activities box. Drawing-toolbar buttons mix full-button boxes (146, 81, 222) with glyph-tight boxes (223-234).

**Major (8)**

- `#218` menu "Cylinder" - **box**: Cylinder shape cell boxed around the glyph only (2266,498,2280,514); every sibling cell uses the full 53x25 cell, here 2247,494,2300,519
- `#219` menu "Cube" - **box**: Cube shape cell boxed around the glyph only (2318,498,2334,514); the cell is 2300,494,2353,519 like its siblings
- `#220` menu "Cloud" - **box**: Cloud shape cell (Symbol Shapes row 2) boxed around the glyph only (2212,569,2228,583); the cell is 2194,564,2247,589 like its siblings
- `#237` button "Activities" - **box**: Activities is typed button but boxed around its glyphs only (12,8,74,19); the button is about 0,0,86,27
- `#257` text "2.56" - **fragment**: second half ("2.56") of the same "12.92 / 2.56" status-bar text line; merge with 261
- `#258` text "0.00" - **fragment**: second half of the same "0.00 x 0.00" status-bar text line; merge with 262
- `#261` text "12.92" - **fragment**: status-bar position readout is one text line "12.92 / 2.56"; this label holds only "12.92" (the slash is unlabeled); should be one label about 1551,1424,1616,1437
- `#262` text "0.00" - **fragment**: status-bar size readout is one text line "0.00 x 0.00"; this label holds only the first "0.00"; should be one label 1935,1426,1995,1435

**Minor (3)**

- `#68` menu ":1.21/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.21/StatusNotifierItem), not a description of the keyboard tray icon
- `#152` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.72/StatusNotifierItem), not a description of the blue shield tray icon
- `#217` menu "Help" - **box**: Help menu-bar item box (553,70,600,89) is shorter than its siblings (y 64-89)

**Patterns**

- `disabled_interactable` (16): #15, #16, #22, #60, #69, #103, #109, #124, #136, #143, #147, #148, #160, #178, #190, #196
- `gnome_status_group` (1): #154
- `icon_as_button` (214): #0, #1, #2, #3, #4, #5, #6, #7, #8, #9, #10, #11, #13, #14, #15, #16, #18, #19, #20, #21, #22, #23, #24, #25, #26, #27, #28, #29, #30, #31, #32, #33, #34, #36, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #48, #49, #50, #51, #52, #54, #55, #56, #57, #58, #59, #60, #61, #62, #64, #65, #66, #67, #68, #69, #70, #71, #72, #74, #75, #76, #77, #78, #79, #80, #81, #82, #83, #84, #85, #86, #87, #88, #89, #90, #91, #92, #93, #94, #95, #96, #97, #98, #99, #100, #101, #102, #103, #104, #105, #106, #108, #109, #110, #111, #112, #114, #115, #116, #117, #118, #119, #120, #121, #123, #124, #125, #126, #127, #128, #130, #131, #132, #133, #135, #136, #137, #138, #139, #140, #142, #143, #144, #145, #146, #147, #148, #149, #150, #151, #152, #153, #156, #157, #158, #159, #160, #161, #162, #163, #164, #165, #166, #167, #168, #169, #170, #173, #174, #175, #176, #177, #178, #179, #181, #182, #183, #184, #185, #186, #187, #188, #189, #190, #191, #192, #193, #194, #196, #197, #198, #200, #201, #202, #203, #204, #205, #206, #207, #208, #209, #210, #211, #213, #215, #216, #218, #219, #220, #221, #222, #223, #224, #225, #226, #227, #228, #229, #230, #231, #232, #233, #234, #236
- `sidebar_tab_as_checkbox` (5): #63, #73, #141, #172, #180

**No label at all**

- LibreOffice Writer dock icon (about 0,301,72,369)
- Help dock icon (about 0,438,72,505)
- status-bar zoom percentage "113%" (2520,1426,2550,1435, labeled in sibling screenshots) plus the zoom slider with - and + buttons
- expander arrow of the sidebar Default section header (about 2163,165,2180,182)
- Pages-pane collapse handle (grey bar with arrow, about 314,736,322,810)

## web_docker_hub_03

Docker Hub · 94 labels · Text lines, header icons and cookie bar are right; the table-row links are boxed to their full cell width instead of the drawn text/bar, and the two tabs are typed link. Search pill 2 is typed button (DOM) though it is drawn as a search field - owner's call.

**Major (8)**

- `#12` link "Overview" - **type**: 'Overview' is a tab in the Overview/Tags tab strip (underline indicator on the selected one), typed link; brief puts tabs under menu
- `#13` link "Tags" - **type**: 'Tags' is the selected tab of the tab strip, typed link; brief puts tabs under menu
- `#19` link  - **box**: digest link box runs to x=625 but the link text '4f036186d2ed' ends at 351; more than half of the box is empty row space
- `#20` link  - **box**: vulnerability-bar link box runs to x=2074 but the drawn bar (five count cells) ends at about 1570; over half of the box is blank
- `#21` link  - **box**: digest link box runs to x=625 but the link text 'a8d6c82ecdf3' ends at 348; more than half of the box is empty
- `#22` link  - **box**: vulnerability-bar link box runs to x=2074 but the drawn bar ends at about 1570; over half of the box is blank
- `#23` link  - **box**: digest link box runs to x=625 but the link text '67b3eccfc308' ends at 347; more than half of the box is empty
- `#24` link  - **box**: vulnerability-bar link box runs to x=2074 but the drawn bar ends at about 1570; over half of the box is blank

**Minor (2)**

- `#0` link "Claim credits" - **text**: link carries text 'Claim credits' although the same words are already in text line 61; like breadcrumb links 9/10 it should carry them as caption (its box also includes the arrow glyph)
- `#15` input "Filter tags" - **box**: 'Filter tags' input box (547-839) covers only the inner text area; the drawn field runs from about x=455 to 880 (magnifier 35 sits inside the field but outside this box)

**No label at all**

- chevron of the 'Newest' sort dropdown (about 350,838,385,868) has no icon label
- arrow glyph after 'Claim credits' (about 1790,22,1815,44) has no icon label

## gui360_word_1_22

Word · 139 labels · Ribbon, image and text-box lines are accurate; errors are the systematic search/AutoSave/zoom-slider/scrollbar/header ones, the text-only Text Predictions box and the last clipped text line's box. Dropdown buttons typed 'menu' left unflagged as a convention; cut/copy icons (82,83) are greyed out but interactable=yes.

**Major (8)**

- `#1` menu "Search" - **type**: title-bar Search box is a text field; type should be input, not menu
- `#66` button "AutoSave" - **type**: AutoSave control is a toggle switch (AutoSave + Off pill); type should be checkbox, not button
- `#69` input "Header -Section 1-" - **stray**: 'Header -Section 1-' covers only blank white page margin; nothing distinct is drawn there (it is just the top of the page that label 70 continues)
- `#71` other  - **stray**: no scrollbar is drawn at 1015-1032 (auto-hidden); the strip is uniform empty gray
- `#77` button "Zoom Out" - **fragment**: left half of the zoom slider track labeled as a 'Zoom Out' button (duplicate caption of 76); the slider 871-971 should be one 'other' label
- `#78` button "Zoom In" - **fragment**: right half of the zoom slider track labeled as a 'Zoom In' button (duplicate caption of 79); belongs to one slider label, thumb at 917-922 is uncovered
- `#115` button "Text Predictions: On" - **box**: status-bar button boxed around its words only (300,714,402,722); siblings 72/73/75 use the full button 707-728 plus a separate text label
- `#138` text "or mimicry. Found in" - **box**: box starts at x=726 and leaves out the leading 'or' (line starts at ~709) although text says 'or mimicry. Found in'; the line is also half cut off by the status bar

**Minor (1)**

- `#18` input "Mode" - **type**: 'Editing' mode switcher is a dropdown button (pencil + Editing + chevron), not a text field/combo; button or menu like the other dropdowns

**No label at all**

- status-bar word count button '455 characters' (only its text 118 is labeled)
- zoom slider as a whole / its thumb at ~917-922,707-728

## ariaui_552_c4ee309e

LibreOffice · 87 labels · Toolbar icons, dialog buttons and texts are mostly right; main errors are text-only boxes on the wizard step rows, full-width boxes on the heading/radios/checkboxes, glyph-only boxes on window buttons, an empty Name Box text, and three wrong types.

**Major (7)**

- `#13` input "A1" - **text**: Name Box shows 'A1' but text is empty ('A1' is only in caption and no text label covers it): text should be "A1"; box also stops at x=141 and leaves out the drop-down arrow (control runs to about x=175)
- `#21` text "Choose a Data Range" - **box**: heading text 'Choose a Data Range' ends at about x=862 but the box runs to x=1409 (about 80% empty space)
- `#33` menu "Chart Type" - **box**: wizard step row 'Chart Type': box hugs the words only (72px wide); the clickable row spans the whole steps list, about x=494..694
- `#34` menu "Data Range" - **box**: wizard step row 'Data Range' (the highlighted one): box hugs the words only; the highlighted row is about 494,390,694,419
- `#35` menu "Data Series" - **box**: wizard step row 'Data Series': box hugs the words only; the clickable row spans about x=494..694
- `#36` menu "Chart Elements" - **box**: wizard step row 'Chart Elements': box hugs the words only; the clickable row spans about x=494..694
- `#85` button "Sheet1" - **type**: 'Sheet1' is a sheet tab, not a button: type should be menu

**Minor (13)**

- `#10` other "Vertical scroll bar" - **box**: vertical scroll bar box starts at y=187 inside the blue infobar (touching its close X); the scroll bar really starts below the infobar at about y=207
- `#15` checkbox "First column as label" - **box**: checkbox 'First column as label': box runs the full dialog width to x=1409; checkbox plus label ends at about x=874
- `#16` checkbox "First row as label" - **box**: checkbox 'First row as label': box runs the full dialog width to x=1409; checkbox plus label ends at about x=850
- `#17` checkbox "Data series in columns" - **box**: radio 'Data series in columns': box runs the full dialog width to x=1409; radio plus label ends at about x=886
- `#18` checkbox "Data series in rows" - **box**: radio 'Data series in rows': box runs the full dialog width to x=1409; radio plus label ends at about x=862
- `#20` text "Data range:" - **box**: 'Data range:' box is 34px tall (the full field height); the glyphs are only about y=410..425
- `#27` icon "minimize window" - **box**: minimize: box is an 8x1px line on the glyph; the round window button is about 22px across (roughly 1823,34,1845,56)
- `#28` icon "restore window" - **box**: restore: box is only the 8x8 glyph; the round window button is about 22px across
- `#29` icon "close window" - **box**: close window: box is only the 8x8 X glyph; the round window button is about 22px across
- `#30` text "Untitled 1 - LibreOffice Calc" - **box**: title box ends at x=1035 and cuts off 'alc' of 'Untitled 1 - LibreOffice Calc' (text ends at about x=1060)
- `#32` icon "close dialog" - **box**: close dialog: box is only the 8x8 X glyph; the round dialog close button is about 22px across
- `#78` button "Activities" - **box**: Activities button: box hugs the word only; the clickable panel button is taller/wider (about 8,0,90,27)
- `#79` button "Nov 15 03:19" - **box**: clock button: box hugs the date text only; the clickable panel button is the full bar height and also holds the bell icon (label 80)

**Patterns**

- `gnome_status_group` (1): #1
- `icon_as_button` (2): #11, #12

**No label at all**

- spreadsheet column headers A..V (y about 217) and row headers 1..47 - none labeled
- the embedded chart object and its axis numbers (0..12) at about (124,228,712,573)
- Name Box drop-down arrow at about (158,147)
- horizontal scroll bar at about y=1027 (x 4..885)
- sidebar Properties deck icon on the right edge at about (1892,193)

## gui360_word_1_1

Word · 129 labels · Ribbon and status bar are well covered and texts are accurate; errors are the search box type, AutoSave switch type, split zoom slider, invisible scrollbar and blank header region. Dropdown buttons are consistently typed 'menu' (0,2,19,20,29,36,40,42,44,48,49,51,53,54,57,63,66) - left unflagged as a convention; cut/copy/paste icons (80,81,112) are greyed out but interactable=yes.

**Major (7)**

- `#1` menu "Search" - **type**: title-bar Search box is a text field; type should be input, not menu
- `#65` button "AutoSave" - **type**: AutoSave control is a toggle switch (AutoSave + Off pill); type should be checkbox, not button
- `#67` input "Header -Section 1-" - **stray**: 'Header -Section 1-' covers only blank white page margin; nothing distinct is drawn there (it is just the top of the page that label 68 continues)
- `#69` other  - **stray**: no scrollbar is drawn at 1015-1032 (auto-hidden); the strip is uniform empty gray
- `#75` button "Zoom Out" - **fragment**: left half of the zoom slider track labeled as a 'Zoom Out' button (duplicate caption of 74); the slider 871-971 should be one 'other' label
- `#76` button "Zoom In" - **fragment**: right half of the zoom slider track labeled as a 'Zoom In' button (duplicate caption of 77); belongs to one slider label, thumb at 917-922 is uncovered
- `#113` button "Text Predictions: On" - **box**: status-bar button boxed around its words only (306,714,408,722); siblings 70/71/73 use the full button 707-728 plus a separate text label

**Minor (2)**

- `#18` input "Mode" - **type**: 'Editing' mode switcher is a dropdown button (pencil + Editing + chevron), not a text field/combo; button or menu like the other dropdowns
- `#128` text "In the upper left corner of the rectangle, there is a small vertical black line extending" - **box**: text line is cut off by the status bar at y~706 (only top half of glyphs visible) but box runs to 711 into the status bar

**No label at all**

- status-bar word count button '2191 characters' (only its text 124 is labeled)
- zoom slider as a whole / its thumb at ~917-922,707-728

## gui360_word_1_105

Word · 123 labels · Blank document; ribbon/status bar labels accurate apart from the same systematic errors as the other Word screens (search box type, AutoSave switch type, split zoom slider, invisible scrollbar, blank header region). Dropdown buttons typed 'menu' left unflagged as a convention; cut/copy icons (83,84) are greyed out but interactable=yes.

**Major (7)**

- `#1` menu "Search" - **type**: title-bar Search box is a text field; type should be input, not menu
- `#66` button "AutoSave" - **type**: AutoSave control is a toggle switch (AutoSave + Off pill); type should be checkbox, not button
- `#69` input "Header -Section 1-" - **stray**: 'Header -Section 1-' covers only blank white page margin; nothing distinct is drawn there (it is just the top of the page that label 70 continues)
- `#71` other  - **stray**: no scrollbar is drawn at 1015-1032 (auto-hidden); the strip is uniform empty gray
- `#78` button "Zoom Out" - **fragment**: left half of the zoom slider track labeled as a 'Zoom Out' button (duplicate caption of 77); the slider 871-971 should be one 'other' label
- `#79` button "Zoom In" - **fragment**: right half of the zoom slider track labeled as a 'Zoom In' button (duplicate caption of 80); belongs to one slider label, thumb at 917-922 is uncovered
- `#116` button "Text Predictions: On" - **box**: status-bar button boxed around its words only (337,714,439,722); siblings 72/73/74/76 use the full button 707-728 plus a separate text label

**Minor (1)**

- `#18` input "Mode" - **type**: 'Editing' mode switcher is a dropdown button (pencil + Editing + chevron), not a text field/combo; button or menu like the other dropdowns

**No label at all**

- status-bar word count button '0 characters' (only its text 119 is labeled)
- zoom slider as a whole / its thumb at ~917-922,707-728

## web_windy_01

Windy · 120 labels · Text and boxes are accurate (map place names intentionally unlabeled). Main problem is clickable map-UI buttons marked non-interactable.

**Major (7)**

- `#4` icon  - **interactable**: the round red play button of the timeline is marked interactable=no; should be yes
- `#28` icon "" - **interactable**: hurricane toolbar button marked interactable=no while its toolbar siblings 111-117 are yes; should be yes
- `#29` icon "" - **interactable**: fullscreen toolbar button marked interactable=no while its toolbar siblings are yes; should be yes
- `#30` icon "" - **interactable**: wind-sock toolbar button marked interactable=no while its toolbar siblings are yes; should be yes
- `#31` icon "" - **interactable**: '...' more toolbar button marked interactable=no while its toolbar siblings are yes; should be yes
- `#32` icon  - **interactable**: the locate-me (crosshair) button at the right end of the search box is marked interactable=no; should be yes
- `#43` icon  - **interactable**: the X that closes the 'New in Windy' news card is marked interactable=no; should be yes

**Minor (1)**

- `#46` text "°" - **fragment**: the degree sign of the big '47°' reading is labeled on its own; it belongs with text 44

**Patterns**

- `layer_button_not_interactable` (11): #17, #18, #19, #20, #21, #22, #23, #24, #25, #26, #27

**No label at all**

- model selector buttons ECMWF / GFS / ICON / '3 more...' (1597-1905, 1015-1040) have only text labels, no control label
- '3D' toolbar button (about 1700-1745, 950-977) has only a text label
- 'More layers...' button (1800-1900, 506-530) has only a text label
- timeline slider / progress bar (115-1550, 1040-1048) has no label

## osatlas_20240911_213623

LibreOffice · 126 labels · Toolbar, dock and most menu rows are accurate; problems are the bundled system-tray label, five View-menu rows boxed around their words only, a 1-px minimize box, sidebar tabs typed checkbox, icon-only buttons typed 'button', and unlabeled grid header text.

**Major (6)**

- `#86` menu "Formula Bar" - **box**: menu row boxed around its check mark and words only (163,196,266,211); should be the full row about 155,190,467,215 like its siblings
- `#87` menu "View Grid Lines" - **box**: menu row boxed around its check mark and words only (163,272,287,287); should be the full row about 155,266,467,291 like its siblings
- `#88` menu "Show Formula" - **box**: menu row boxed around its words only (184,348,456,363); should be the full row about 155,342,467,367 like its siblings
- `#92` menu "Navigator" - **box**: menu row boxed around its words only (185,551,458,565); should be the full row about 155,544,467,569 like its siblings
- `#93` menu "Full Screen" - **box**: menu row boxed around its words only (185,601,458,616); should be the full row about 155,594,467,620 like its siblings
- `#110` icon "minimize window" - **box**: box is 8x1 px on the dash glyph (2470,47,2478,48); minimize button should be about 2464,35,2484,55 like the close button

**Minor (6)**

- `#89` menu "Freeze Rows and Columns" - **box**: 'Freeze Rows and Columns' row box is cropped on the left and top (185,424,467,443); full row is about 155,418,467,443
- `#91` menu "Styles" - **box**: 'Styles' row box starts at x=184; full row is 155,494,467,519 like its siblings
- `#94` menu "Styles" - **box**: 'Styles' menu box starts at y=70 while sibling menu-bar items are y 64..89; should be 325,64,381,89
- `#95` menu "Help" - **box**: 'Help' menu box starts at y=70 while sibling menu-bar items are y 64..89; should be 605,64,652,89
- `#97` input "Input line" - **box**: input line box starts at x=400 but its left 67 px are hidden under the open View menu (menu ends at x=467); visible part is 467,172,2486,196
- `#111` icon "restore window" - **box**: box is the 8x8 glyph only; restore button hit area is about 2498,35,2518,55 (close button 112 is boxed 20x20)

**Patterns**

- `disabled_interactable` (8): #8, #33, #47, #52, #56, #63, #74, #85
- `gnome_status_group` (1): #115
- `icon_as_button` (56): #0, #3, #7, #8, #10, #12, #14, #15, #17, #18, #19, #20, #21, #22, #23, #24, #27, #29, #31, #32, #33, #34, #35, #37, #39, #40, #41, #44, #45, #46, #47, #48, #49, #50, #52, #53, #54, #56, #58, #59, #61, #63, #65, #66, #67, #68, #69, #70, #71, #74, #75, #76, #77, #79, #81, #82
- `shortcut_not_in_text` (6): #84, #88, #90, #91, #92, #93

**No label at all**

- column header letters E..AA (only 'AB' and 'AC' have text labels) and the row numbers 1..68
- visible part of the font name box showing 'Liberatio' left of the View menu (about 84,131,155,164)
- visible left part of the Open toolbar button (folder icon, about 128,91,155,126)
- Activities button and clock button in the top bar (only their text lines 6 and 117 are labeled)
- status-bar icons: selection mode (about 1830,1424,1848,1437) and document-modified indicator (about 1861,1423,1875,1437)

## osatlas_20240912_150208

LibreOffice · 169 labels · Transition grid and Modify Transition panel are well labeled; real errors are two status-bar lines split into fragments, the None cell and the Decrease spin button boxed around glyphs.

**Major (6)**

- `#131` menu "None" - **box**: None transition cell boxed around its icon and word only (2210,212,2246,255); every sibling cell uses the full 91x55 cell, here 2182,206,2273,261
- `#139` button "Decrease" - **box**: Decrease spin button boxed around the minus glyph only (2441,1306,2451,1308, 10x2 px); the button is about 2430,1290,2464,1322, like Increase (140)
- `#158` text "TextEdit: Paragraph" - **fragment**: status-bar text is one line "TextEdit: Paragraph 1, Row 1, Column 2"; this label stops at "TextEdit: Paragraph" and the "1," is unlabeled; should be one label about 155,1424,371,1437
- `#159` text "0.00" - **fragment**: status-bar position readout is one text line "0.00 / 2.56"; this label holds only "0.00" (the slash is unlabeled); should be one label about 1508,1426,1567,1437
- `#160` text "2.56" - **fragment**: second half ("2.56") of the same "0.00 / 2.56" status-bar text line; merge with 159
- `#168` text "Row 1, Column 2" - **fragment**: tail ("Row 1, Column 2") of the same status-bar line "TextEdit: Paragraph 1, Row 1, Column 2"; merge with 158

**Minor (5)**

- `#136` image "Slide 1 thumbnail" - **box**: Slide 1 thumbnail box (84,213,253,327) also takes in the slide number and selection highlight, while Slide 2 (107) is boxed around the thumbnail picture only; picture is about 108,215,249,322
- `#132` menu "Help" - **box**: Help menu-bar item box (583,70,630,89) is shorter than its siblings (y 64-89)
- `#133` button "Firefox Web Browser" - **box**: Firefox dock item typed button but boxed around the picture only (4,39,59,85); sibling dock buttons use the full tile, here 0,29,72,97
- `#134` button "LibreOffice Writer" - **box**: LibreOffice Writer dock item typed button but boxed around the picture only (17,312,55,358); the tile is 0,301,72,369
- `#135` button "Help" - **box**: Help dock item typed button but boxed around the picture only (13,448,59,494); the tile is about 0,438,72,505

**Patterns**

- `disabled_interactable` (13): #6, #11, #22, #23, #26, #46, #47, #83, #93, #99, #138, #139, #140
- `gnome_status_group` (1): #81
- `icon_as_button` (76): #0, #1, #2, #3, #4, #5, #6, #7, #11, #12, #13, #15, #16, #17, #19, #20, #22, #23, #25, #27, #28, #32, #33, #34, #35, #36, #39, #40, #43, #44, #45, #46, #47, #50, #51, #52, #54, #57, #58, #59, #61, #63, #65, #66, #70, #72, #74, #76, #82, #84, #86, #87, #88, #93, #94, #95, #97, #99, #100, #105, #107, #111, #114, #119, #120, #123, #128, #133, #134, #135, #139, #140, #143, #144, #145, #146
- `sidebar_tab_as_checkbox` (7): #30, #49, #69, #89, #90, #124, #129

**No label at all**

- sidebar settings gear right of Close Sidebar Deck (about 2529,176,2551,198)
- scrollbar of the transition list (about 2503,206,2513,1050)
- status-bar zoom slider with - and + buttons and the fit-slide icon (about 2350-2500, 1420-1440)
- Activities button has only a text label, no control label
- slide numbers 1 and 2 next to the thumbnails have no text labels

## web_spotify_01

Spotify · 106 labels · Mostly good; real errors are the grouped nav text 82, the two-line union box 37, and three clipped carousel links (47, 48, 62) carrying their full DOM names as text.

**Major (5)**

- `#37` link  - **box**: this is the wrapped "Grand Theft Auto VI" artist link but its box is the two-line union, so it also swallows the explicit badge and the separate "Travis Scott" link (36); it has no text or caption either; should cover only "Grand Theft" + "Auto VI" with caption "Grand Theft Auto VI"
- `#47` link "Run Away With Me" - **text**: card is clipped at the carousel edge: only "Run" is drawn in the box but text says "Run Away With Me", and text label 92 already carries "Run"; full title belongs in caption, text empty
- `#48` link "Carly Rae Jepsen" - **text**: clipped at the carousel edge: only "Carl" (half a y) is drawn but text says "Carly Rae Jepsen", and text label 93 already carries the visible word; full name belongs in caption, text empty
- `#62` link "Rihanna" - **text**: clipped at the carousel edge: only "Riha" is drawn in the box but text says "Rihanna"; text should be "Riha" with the full name in caption
- `#82` text "Premium Support Download" - **grouped**: one text box spans three separate nav items "Premium", "Support", "Download" and repeats the text already carried by buttons 5, 6 and 7; delete it or split into three text lines (then move 5-7 text to caption)

**Minor (9)**

- `#22` link "Cookies" - **box**: "Cookies" link box runs 32px past the end of the word (word ends at x=152, box at 184)
- `#26` link "Show all" - **box**: "Show all" link box is 96px tall with about 50px of empty space above the words (words sit at y 190-230)
- `#50` link "Show all" - **box**: "Show all" link box is 96px tall with about 50px of empty space above the words (words sit at y 939-979)
- `#64` link "Show all" - **box**: "Show all" link box is 90px tall with about 50px of empty space above the words (words sit at y 1598-1636)
- `#79` text "(from GTAVI: The" - **text**: the drawn line ends with a truncation ellipsis ("(from GTAVI: The…") that the text and the box (stops at x=1799, ellipsis runs to about 1820) leave out
- `#93` text "Carly" - **text**: text "Carly" but the y is cut in half by the carousel edge; drawn text is effectively "Carl"
- `#94` icon "explicit" - **box**: box hugs only the E glyph (12x18px); the explicit badge is the rounded square around it, about 1166,688-1196,720
- `#95` icon "explicit" - **box**: box hugs only the E glyph; the explicit badge is the rounded square around it, about 1557,733-1587,765
- `#96` icon "explicit" - **box**: box hugs only the E glyph; the explicit badge is the rounded square around it, about 2339,733-2369,765

**No label at all**

- clipped sixth artist card: the dim "Artis" subtitle under "Riha" (about 2729,1444-2784,1465) has no text label while the five other "Artist" subtitles do

## ariaui_339_2bcb6431

Firefox · 62 labels · File-chooser dialog over a dimmed Firefox window: dialog controls are boxed around their words rather than their shapes (Cancel, sidebar rows, CSV File combo), Activities is mislabelled as plain text, plus the systematic icon-only-button typing.

**Major (5)**

- `#21` text "No passwords saved" - **box**: box spans the whole sidebar width (15-304) but the glyphs 'No passwords saved' only cover about x=91-228
- `#25` button "Cancel" - **box**: Cancel button boxed around its word only (555,382,603,394); the visible button shape is about 538,372,621,406
- `#28` input "CSV File" - **box**: file-type combo box boxed around 'CSV File' and the chevron only (1291,710,1369,722); the visible control is about 1281,700,1382,733
- `#30` menu "Recent" - **box**: selected sidebar row 'Recent' boxed around its icon and word only (552,430,622,445); the highlighted row is about 538,419,699,455
- `#60` text "Activities" - **interactable**: 'Activities' is the clickable GNOME top-bar button but is labelled as non-interactable text; sibling screenshots label it button/yes

**Minor (8)**

- `#15` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#31` menu "Home" - **box**: file-chooser sidebar row 'Home' boxed around its icon and word only; the clickable row spans the sidebar (about x=538-699, ~37px tall)
- `#32` menu "Desktop" - **box**: file-chooser sidebar row 'Desktop' boxed around its icon and word only; the clickable row spans the sidebar (about x=538-699, ~37px tall)
- `#33` menu "Documents" - **box**: file-chooser sidebar row 'Documents' boxed around its icon and word only; the clickable row spans the sidebar (about x=538-699, ~37px tall)
- `#34` menu "Downloads" - **box**: file-chooser sidebar row 'Downloads' boxed around its icon and word only; the clickable row spans the sidebar (about x=538-699, ~37px tall)
- `#35` menu "Music" - **box**: file-chooser sidebar row 'Music' boxed around its icon and word only; the clickable row spans the sidebar (about x=538-699, ~37px tall)
- `#36` menu "Pictures" - **box**: file-chooser sidebar row 'Pictures' boxed around its icon and word only; the clickable row spans the sidebar (about x=538-699, ~37px tall)
- `#49` menu "Passwords" - **box**: active tab box stops at y=57 but the tab shape runs to y~69 (272,31,493,69); bottom of the tab is cut off

**Patterns**

- `gnome_status_group` (1): #24
- `icon_as_button` (15): #0, #1, #2, #3, #4, #5, #6, #7, #11, #12, #13, #14, #15, #17, #19

**No label at all**

- notification bell icon in the top bar right of the clock (~1014,5,1036,22)
- folder icon at the left of the 'Downloads' file row (~714,446,730,462)

## gui360_word_1_95

Word · 141 labels · Body text lines and ribbon are accurate; same systematic Word-chrome errors as the other gui360_word screens (phantom scrollbar, split zoom slider, Search/AutoSave types).

**Major (5)**

- `#1` menu "Search" - **type**: the title-bar Search box is a text field; should be type input, not menu
- `#65` button "AutoSave" - **type**: AutoSave is a toggle switch (shown Off); should be type checkbox, not button
- `#71` other  - **stray**: vertical scroll bar label on a blank strip: no scrollbar track, thumb or arrows are drawn in 1015-1032 x 221-706 (Word has auto-hidden it)
- `#78` button "Zoom Out" - **fragment**: this is the left half of the zoom slider track (minus button is 77), typed button 'Zoom Out'; the slider (871-971, incl. thumb at 917-922) should be one `other` label
- `#79` button "Zoom In" - **fragment**: this is the right half of the zoom slider track (plus button is 80), typed button 'Zoom In'; belongs to one slider label with 78

**Minor (5)**

- `#6` button "File Tab" - **type**: File is a ribbon tab like Home/Insert (typed menu) but is typed button
- `#18` input "Mode" - **type**: the 'Editing' mode switcher is a dropdown button, not a text field/combo box; type input is doubtful (button)
- `#68` input "Header -Section 1-" - **stray**: 'Header -Section 1-' is a blank band at the top of the page with no visible boundary of its own; nothing is drawn that distinguishes it from the page labeled by 69
- `#70` link "artificial intelligence (AI)" - **text**: link carries text 'artificial intelligence (AI)' although the same words are already text on line label 131; the other two links (87, 88) use caption instead; box also starts 4 px above the line
- `#86` button "Text Predictions: On" - **box**: status-bar button 'Text Predictions: On' is boxed around its words only (355,714,457,722); the other status-bar buttons are boxed full height (y 707-728) with a separate text label inside

**Patterns**

- `disabled_interactable` (2): #83, #84
- `dropdown_button_as_menu` (10): #0, #2, #19, #20, #48, #49, #51, #53, #54, #63
- `icon_as_button` (35): #3, #4, #5, #21, #22, #24, #26, #27, #28, #29, #30, #31, #32, #33, #34, #35, #36, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #50, #52, #57, #67, #75, #77, #80

**No label at all**

- status-bar word-count button around '7089 characters' (about 134,707,235,728); only its text line is labeled
- zoom slider as a single control (about 871,707,971,728)
- account avatar circle 'U' (about 852,20,876,44)

## osatlas_20240912_113754

LibreOffice · 116 labels · Five menu/submenu rows are boxed on their words only while their neighbours are full rows; several controls labeled in the sibling screenshots (New, view-mode icons, zoom slider) are missing here.

**Major (5)**

- `#92` menu "Design Mode" - **box**: Form-menu row 'Design Mode' is boxed around its check mark and words only (442,95,550,110); the clickable row is about 434,90,659,115.
- `#94` menu "Form Navigator..." - **box**: Form-menu row 'Form Navigator...' is boxed around its words only (464,503,578,517); the clickable row is about 434,496,659,521.
- `#95` menu "Date Field" - **box**: Submenu row 'Date Field' is boxed around its words only (687,348,753,360); the clickable row is about 657,342,820,367.
- `#96` menu "Time Field" - **box**: Submenu row 'Time Field' is boxed around its words only (686,373,754,385); the clickable row is about 657,367,820,392.
- `#97` menu "Pattern Field" - **box**: Submenu row 'Pattern Field' is boxed around its words only (687,448,772,460); the clickable row is about 657,442,820,467.

**Minor (5)**

- `#49` menu "org.kde.StatusNotifierItem-14077-1" - **caption**: Caption 'org.kde.StatusNotifierItem-14077-1' is a raw identifier, not a description of the keyboard/input-source tray icon.
- `#70` menu ":1.72/StatusNotifierItem" - **caption**: Caption ':1.72/StatusNotifierItem' is a raw bus identifier, not a description of the blue shield 'A' tray icon.
- `#93` menu "Formatted Field" - **box**: Row 'Formatted Field' box starts at x=463 and is 19 px tall (463,323,659,342); the full row is about 434,317,659,342.
- `#100` icon "Firefox" - **box**: Dock icon box (starts x=4) also takes in the orange running-indicator dot left of the Firefox icon.
- `#108` text "Sep 12  11:37" - **text**: Clock text has two spaces ('Sep 12  11:37'); the other screenshots of this session transcribe the same clock with one space.

**Patterns**

- `disabled_interactable` (7): #13, #22, #32, #57, #63, #84, #91
- `gnome_status_group` (1): #38
- `gnome_topbar_text_not_interactable` (2): #107, #108
- `icon_as_button` (53): #3, #4, #5, #6, #14, #15, #17, #18, #19, #20, #21, #23, #25, #26, #29, #31, #34, #37, #41, #42, #46, #48, #49, #50, #51, #52, #53, #54, #56, #57, #58, #59, #60, #61, #63, #64, #66, #68, #69, #70, #71, #74, #75, #78, #81, #83, #84, #85, #86, #87, #88, #90, #91
- `sidebar_tab_as_checkbox` (5): #7, #27, #35, #55, #77

**No label at all**

- toolbar 'New' document button at about (84,91,128,126), left of Open
- status bar view-mode icons single-page / multi-page / book at about (2305..2359, 1431)
- status bar zoom slider with -/+ at about (2378,1426,2504,1436)
- status bar selection-mode icon at about (1862,1431) and document-modified icon at about (1892,1431)

## gui360_word_1_65

Word · 170 labels · Ribbon and table text labels are accurate; errors are a phantom scrollbar, the zoom slider split into two fake buttons, and a few wrong types.

**Major (5)**

- `#1` menu "Search" - **type**: the title-bar Search box is a text field; should be type input, not menu
- `#67` button "AutoSave" - **type**: AutoSave is a toggle switch (shown Off); should be type checkbox, not button
- `#72` other  - **stray**: vertical scroll bar label on a blank strip: the document fits the window and no scrollbar track, thumb or arrows are drawn in 1015-1032 x 221-706
- `#78` button "Zoom Out" - **fragment**: this is the left half of the zoom slider track (minus button is 77), typed button 'Zoom Out'; the slider (871-971, incl. thumb at 917-922) should be one `other` label
- `#79` button "Zoom In" - **fragment**: this is the right half of the zoom slider track (plus button is 80), typed button 'Zoom In'; belongs to one slider label with 78

**Minor (4)**

- `#6` button "File Tab" - **type**: File is a ribbon tab like Home/Insert (typed menu) but is typed button
- `#20` input "Mode" - **type**: the 'Editing' mode switcher is a dropdown button, not a text field/combo box; type input is doubtful (button)
- `#70` input "Header -Section 1-" - **stray**: 'Header -Section 1-' is a blank band at the top of the page with no visible boundary of its own; nothing is drawn that distinguishes it from the page labeled by 71
- `#86` button "Text Predictions: On" - **box**: status-bar button 'Text Predictions: On' is boxed around its words only (306,714,408,722); the other status-bar buttons are boxed full height (y 707-728) with a separate text label inside

**Patterns**

- `disabled_interactable` (2): #83, #84
- `dropdown_button_as_menu` (9): #0, #2, #22, #50, #51, #53, #55, #56, #65
- `icon_as_button` (37): #3, #4, #5, #19, #21, #23, #24, #26, #28, #29, #30, #31, #32, #33, #34, #35, #36, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #48, #49, #52, #54, #59, #69, #75, #77, #80

**No label at all**

- status-bar word-count button around '1414 characters' (about 86,707,186,728); only its text line is labeled
- table move handle icon at the table's top-left corner (about 196,313,211,328)
- zoom slider as a single control (about 871,707,971,728)
- account avatar circle 'U' (about 852,20,876,44)
- table cell text '27.00' (about 376,514,407,526) has no label, unlike the other four numbers

## gui360_word_2_147

Word · 146 labels · Text lines and ribbon are accurate; same systematic Word-chrome errors (two phantom scrollbars, split zoom slider, AutoSave typed button).

**Major (5)**

- `#0` button "AutoSave" - **type**: AutoSave is a toggle switch (shown Off); should be type checkbox, not button
- `#84` other  - **stray**: vertical scroll bar label on a blank gutter: the strip 1015-1032 x 210-689 is one flat colour, no track, thumb or arrows drawn
- `#85` other  - **stray**: horizontal scroll bar label on a blank gutter: the strip 32-1015 x 689-706 is one flat colour, no track, thumb or arrows drawn
- `#93` button "Zoom Out" - **fragment**: this is the left half of the zoom slider track (minus button is 92), typed button 'Zoom Out'; the slider (871-971, incl. thumb at 921-926) should be one `other` label
- `#94` button "Zoom In" - **fragment**: this is the right half of the zoom slider track (plus button is 95), typed button 'Zoom In'; belongs to one slider label with 93

**Minor (4)**

- `#10` button "File Tab" - **type**: File is a ribbon tab like Home/Insert (typed menu) but is typed button
- `#23` input "Mode" - **type**: the 'Editing' mode switcher is a dropdown button, not a text field/combo box; type input is doubtful (button)
- `#83` link "artificial intelligence (AI)" - **text**: link carries text 'artificial intelligence (AI)' although the same words are already text on line label 140; the other two links (107, 108) use caption instead; box is also taller than the line (592-615 vs 597-614)
- `#103` button "Text Predictions: On" - **box**: status-bar button 'Text Predictions: On' is boxed around its words only (400,714,502,722); the other status-bar buttons are boxed full height (y 707-728) with a separate text label inside

**Patterns**

- `disabled_interactable` (2): #98, #99
- `dropdown_button_as_menu` (7): #4, #6, #24, #26, #75, #77, #79
- `icon_as_button` (61): #1, #2, #3, #5, #7, #8, #9, #25, #27, #28, #30, #32, #33, #34, #35, #36, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #48, #49, #50, #51, #52, #53, #54, #55, #56, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72, #73, #74, #76, #78, #82, #88, #90, #92, #95

**No label at all**

- status-bar word-count button around '943 words' (about 151,707,226,728); only its text line is labeled
- zoom slider as a single control (about 871,707,971,728)
- ruler tab-selector button at the left end of the horizontal ruler (about 12,190,26,204)
- account avatar circle 'AL' (about 852,20,876,44)

## gui360_word_2_118

Word · 145 labels · Text lines and ribbon are accurate; same systematic Word-chrome errors (two phantom scrollbars, split zoom slider, AutoSave typed button).

**Major (5)**

- `#0` button "AutoSave" - **type**: AutoSave is a toggle switch (shown Off); should be type checkbox, not button
- `#87` other  - **stray**: vertical scroll bar label on a blank gutter: no track, thumb or arrows are drawn in 1015-1032 x 210-689
- `#88` other  - **stray**: horizontal scroll bar label on a blank gutter: no track, thumb or arrows are drawn in 32-1015 x 689-706
- `#99` button "Zoom Out" - **fragment**: this is the left half of the zoom slider track (minus button is 98), typed button 'Zoom Out'; the slider (871-971, incl. thumb at 921-926) should be one `other` label
- `#100` button "Zoom In" - **fragment**: this is the right half of the zoom slider track (plus button is 101), typed button 'Zoom In'; belongs to one slider label with 99

**Minor (3)**

- `#10` button "File Tab" - **type**: File is a ribbon tab like Home/Insert (typed menu) but is typed button
- `#23` input "Mode" - **type**: the 'Editing' mode switcher is a dropdown button, not a text field/combo box; type input is doubtful (button)
- `#83` input "Header -Section 1-" - **stray**: 'Header -Section 1-' is a blank band at the top of the page with no visible boundary of its own; nothing is drawn that distinguishes it from the page labeled by 85

**Patterns**

- `disabled_interactable` (2): #104, #105
- `dropdown_button_as_menu` (7): #4, #6, #24, #26, #75, #77, #79
- `icon_as_button` (64): #1, #2, #3, #5, #7, #8, #9, #25, #27, #28, #30, #32, #33, #34, #35, #36, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #48, #49, #50, #51, #52, #53, #54, #55, #56, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72, #73, #74, #76, #78, #82, #86, #93, #95, #96, #97, #98, #101

**No label at all**

- status-bar word-count button around '101 words' (about 151,707,226,728); only its text line is labeled
- zoom slider as a single control (about 871,707,971,728)
- ruler tab-selector button at the left end of the horizontal ruler (about 12,190,26,204)
- undo dropdown arrow next to the undo icon (about 217,26,227,38)
- account avatar circle 'AL' (about 852,20,876,44)

## gui360_word_2_161

Word · 137 labels · Text lines, the three shape images and the ribbon are accurate; same systematic Word-chrome errors (two phantom scrollbars, split zoom slider, AutoSave typed button).

**Major (5)**

- `#0` button "AutoSave" - **type**: AutoSave is a toggle switch (shown Off); should be type checkbox, not button
- `#83` other  - **stray**: vertical scroll bar label on a blank gutter: the strip 1015-1032 x 210-689 is one flat colour, no track, thumb or arrows drawn
- `#84` other  - **stray**: horizontal scroll bar label on a blank gutter: the strip 32-1015 x 689-706 is one flat colour, no track, thumb or arrows drawn
- `#91` button "Zoom Out" - **fragment**: this is the left half of the zoom slider track (minus button is 90), typed button 'Zoom Out'; the slider (871-971, incl. thumb at 921-926) should be one `other` label
- `#92` button "Zoom In" - **fragment**: this is the right half of the zoom slider track (plus button is 93), typed button 'Zoom In'; belongs to one slider label with 91

**Minor (3)**

- `#10` button "File Tab" - **type**: File is a ribbon tab like Home/Insert (typed menu) but is typed button
- `#23` input "Mode" - **type**: the 'Editing' mode switcher is a dropdown button, not a text field/combo box; type input is doubtful (button)
- `#101` button "Text Predictions: On" - **box**: status-bar button 'Text Predictions: On' is boxed around its words only (368,714,470,722); the other status-bar buttons are boxed full height (y 707-728) with a separate text label inside

**Patterns**

- `disabled_interactable` (2): #96, #97
- `dropdown_button_as_menu` (7): #4, #6, #24, #26, #75, #77, #79
- `icon_as_button` (60): #1, #2, #3, #5, #7, #8, #9, #25, #27, #28, #30, #32, #33, #34, #35, #36, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #48, #49, #50, #51, #52, #53, #54, #55, #56, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72, #73, #74, #76, #78, #82, #88, #90, #93

**No label at all**

- status-bar word-count button around '337 words' (about 151,707,226,728); only its text line is labeled
- zoom slider as a single control (about 871,707,971,728)
- ruler tab-selector button at the left end of the horizontal ruler (about 12,190,26,204)
- account avatar circle 'AL' (about 852,20,876,44)

## gui360_word_1_219

Word · 120 labels · Afrikaans dark-mode screen with a condensed ribbon; labels are accurate, truncated tab names are transcribed consistently (clipped last glyph dropped). Only the systematic AutoSave/zoom-slider/header/track errors plus one overshooting box. Dropdown buttons typed 'menu' left unflagged as a convention.

**Major (5)**

- `#52` button "Outostoor" - **type**: Outostoor (AutoSave) control is a toggle switch; type should be checkbox, not button
- `#60` button "Bekyk van ver" - **fragment**: left half of the zoom slider track labeled as a zoom-out button (duplicate caption of 59); the slider 871-971 should be one 'other' label
- `#61` button "Bekyk nader" - **fragment**: right half of the zoom slider track labeled as a zoom-in button (duplicate caption of 62); belongs to one slider label, thumb at 917-922 is uncovered
- `#64` input "Loopkop -Seksie 1-" - **stray**: 'Loopkop -Seksie 1-' (header) covers only blank page margin; nothing distinct is drawn there (it is just the top of the page that label 65 continues)
- `#68` button "Bladsy Af" - **fragment**: 'Bladsy Af' (page down) is just the empty scrollbar track below the thumb (1015,447,1032,689), a piece of scrollbar 66 with nothing drawn in it, not a separate button

**Minor (2)**

- `#23` input "Modus" - **type**: 'Redigeer tans' mode switcher is a dropdown button (pencil + text + chevron), not a text field/combo; button or menu like the other dropdowns
- `#42` button "Ghostw" - **box**: Ghostwriter button is clipped by the ribbon scroll button 43 at x~983, but the box runs on to 1007 (under 43 and into empty ribbon)

**No label at all**

- status-bar word count button '1570 karakters' (only its text 101 is labeled)
- zoom slider as a whole / its thumb at ~917-922,707-728
- group caption text 'be amaz' under Ghostwriter at ~945,172,983,181 has no text label

## gui360_word_1_161

Word · 125 labels · Dark-mode screen; labels are accurate and the scrollbar is genuinely visible here. Remaining errors are the systematic ones (search box type, AutoSave switch type, split zoom slider) plus the empty track piece 82. Dropdown buttons typed 'menu' left unflagged as a convention.

**Major (5)**

- `#1` menu "Search" - **type**: title-bar Search box is a text field; type should be input, not menu
- `#66` button "AutoSave" - **type**: AutoSave control is a toggle switch (AutoSave + Off pill); type should be checkbox, not button
- `#75` button "Zoom Out" - **fragment**: left half of the zoom slider track labeled as a 'Zoom Out' button (duplicate caption of 74); the slider 871-971 should be one 'other' label
- `#76` button "Zoom In" - **fragment**: right half of the zoom slider track labeled as a 'Zoom In' button (duplicate caption of 77); belongs to one slider label, thumb at 917-922 is uncovered
- `#82` button "Page down" - **fragment**: 'Page down' is just the empty scrollbar track below the thumb (1015,447,1032,689), a piece of scrollbar 80 with nothing drawn in it, not a separate button

**Minor (1)**

- `#18` input "Mode" - **type**: 'Editing' mode switcher is a dropdown button (pencil + Editing + chevron), not a text field/combo; button or menu like the other dropdowns

**No label at all**

- status-bar word count button '18 characters' (only its text 121 is labeled)
- zoom slider as a whole / its thumb at ~917-922,707-728

## web_adminlte_01

AdminLTE · 136 labels · Boxes and texts are accurate; text boxes are line-height tall (loose top/bottom) throughout. Real issues: avatars typed icon, '53%' split in two.

**Major (5)**

- `#42` icon "User Image" - **type**: round user avatar photo typed icon; it is a picture, should be image
- `#49` icon "message user image" - **type**: chat avatar photo typed icon; should be image
- `#50` icon "message user image" - **type**: chat avatar photo typed icon; should be image
- `#92` text "53" - **fragment**: the stat reads '53%' as one number; this label holds only '53' and the superscript % is split off as label 94 - should be one text label '53%'
- `#94` text "%" - **fragment**: superscript '%' of the '53%' stat labeled on its own; merge into label 92

**Patterns**

- `glyph_as_image` (4): #43, #44, #45, #46
- `icon_as_button` (2): #4, #5
- `nav_row_as_link` (18): #12, #13, #14, #15, #16, #17, #18, #19, #20, #21, #22, #23, #24, #25, #26, #27, #33, #34

**No label at all**

- AdminLTE logo picture in the brand bar (about 42,20-108,88)
- sidebar row icons (gauge, circles, grid, copy, pie, tree, edit, table, calendar, image, columns, envelope, book, plus-square) - none labeled
- sidebar expand chevrons at the right of rows 12, 17-21, 25-27
- arrow-circle icons after each 'More info' (29-32)

## web_tumblr_01

Tumblr · 136 labels · Text and controls are accurate; problems are boxes that continue under the bottom sign-up banner, post pictures typed button, and header-strip container links.

**Major (4)**

- `#27` button  - **type**: this is the post's picture (a tweet screenshot) typed button; should be image, interactable yes
- `#36` button  - **type**: this is the post's picture (Stegosaurus illustration) typed button; should be image, interactable yes
- `#51` button  - **box**: post image box runs to y=1800 but the purple sign-up banner covers everything below y~1576; only 1412-1576 (under half the box) is visible
- `#51` button  - **type**: this is the post's picture typed button; should be image, interactable yes

**Minor (7)**

- `#23` link  - **grouped**: one 'link' box around the whole post header strip, which holds separate controls (avatar 24, name link 25, badges, More options 26); looks like a container rather than one link - please verify
- `#32` link  - **grouped**: one 'link' box around the whole post header strip (avatar 33, name link 34, More options 35); looks like a container rather than one link - please verify
- `#36` button  - **box**: post image box runs to y=1765 underneath the purple sign-up banner; visible part ends at y~1576
- `#37` link  - **grouped**: one 'link' box around the whole post header strip (avatar 38, name link 39, More options 40); looks like a container rather than one link - please verify
- `#45` link  - **grouped**: one 'link' box around the whole post header strip (avatars 46/47, name links 48/49, More options 50); looks like a container rather than one link - please verify
- `#67` link  - **box**: sponsored-ad link box runs to y=1800 underneath the purple sign-up banner; visible part ends at y~1576
- `#103` text "ALL-AMERICAN..." - **box**: text is 'ALL-AMERICAN...' but the box stops at x=2354 before the drawn ellipsis (which ends ~2375)

**Patterns**

- `avatar_as_icon` (5): #24, #33, #38, #46, #47

**No label at all**

- thumbnail pictures in the four trending cards (e.g. 1188,162-1316,290 in card 14) have no image label
- blog avatar pictures in the four Trending Blogs rows (e.g. 2048,294-2122,368) have no image label

## osatlas_20240912_143643

LibreOffice · 189 labels · Shapes popup and drawing toolbar are labeled accurately, but several controls labeled in sibling screenshots are absent here (window controls, sidebar gear, zoom slider, Text Box), two gallery captions are swapped, and two status-bar text boxes clip their first character.

**Major (4)**

- `#108` input "Font Size" - **text**: Font Size field visibly shows '28' but text is empty and no text-line label covers it (sibling fields 132/0 have text labels 182/183)
- `#146` image "green circle with outward arrows" - **caption**: caption says 'outward arrows' but the eight arrows point inward at the green circle; captions of 146 and 147 are swapped
- `#147` image "green circle with inward arrows" - **caption**: caption says 'inward arrows' but the arrows point outward from the green circle; captions of 146 and 147 are swapped
- `#181` text "Activities" - **interactable**: Activities is the clickable GNOME top-bar button but is labeled as plain non-interactable text (other screenshots of this desktop label it button/yes); no button label exists for it

**Minor (5)**

- `#123` menu ":1.21/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.21/StatusNotifierItem', not a description of the keyboard tray icon
- `#131` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.72/StatusNotifierItem', not a description of the blue shield tray icon
- `#180` text "100%" - **box**: box starts at x=2526 and leaves the '1' of '100%' outside; should start at about x=2520
- `#184` text "0 words, 0 characters" - **box**: box starts at x=494 and leaves the leading '0' of '0 words, 0 characters' outside; should start at about x=484
- `#188` text "Sep 12  14:36" - **text**: text has two spaces ('Sep 12  14:36'); drawn as a single gap, and the same clock in sibling screenshots is transcribed with one space

**Patterns**

- `disabled_interactable` (5): #14, #29, #69, #87, #110
- `gallery_first_column_loose_box` (11): #143, #146, #149, #152, #155, #158, #161, #164, #167, #170, #173
- `gnome_status_group` (1): #81
- `icon_as_button` (109): #1, #3, #4, #5, #6, #7, #8, #9, #10, #11, #12, #13, #14, #16, #17, #18, #19, #20, #21, #22, #23, #24, #26, #27, #28, #29, #30, #31, #34, #35, #36, #38, #39, #40, #41, #42, #44, #45, #46, #47, #48, #50, #52, #53, #54, #55, #56, #57, #58, #59, #60, #61, #63, #64, #65, #66, #67, #68, #69, #70, #72, #73, #74, #75, #76, #77, #78, #79, #82, #83, #84, #85, #86, #87, #88, #89, #91, #92, #93, #94, #95, #97, #98, #100, #101, #102, #103, #105, #106, #107, #109, #110, #112, #114, #115, #118, #119, #120, #121, #122, #123, #125, #126, #127, #128, #129, #131, #133, #134
- `sidebar_tab_as_checkbox` (5): #15, #33, #51, #99, #124

**No label at all**

- 'New' toolbar button (document icon + dropdown) at about 84,91,128,126 and 'Text Box' toolbar button at about 803,91,836,126 (between Chart 57 and Page Break 72)
- window minimize and restore buttons at about 2470,47 and 2504,41 (only close 142 is labeled) and the close-document X at about 2538,72,2546,80
- sidebar settings gear at about 2529,176,2551,198
- status-bar view-layout icons (single, multi, book at x 2305-2359, y 1426-1436) and zoom slider at about 2378,1426,2504,1436
- top-bar clock button (only its text line 188 is labeled, non-interactable)

## web_mastodon_01

Mastodon · 69 labels · Mostly good; errors are the empty emoji text label, the photo typed as link and avatars typed as icon.

**Major (4)**

- `#19` icon "@redsad@ohai.social" - **type**: 80px round profile photo typed icon; should be image (interactable=yes). Box is also 16px too wide on the right: the avatar is about 874,348-954,428
- `#23` link  - **type**: this is the post's photo attachment (the pineapple pizza picture) typed link; should be image, interactable=yes
- `#32` icon "@molly0xfff@hachyderm.io" - **type**: round profile photo (clipped by the bottom edge) typed icon; should be image. Box is also 16px too wide on the right: the avatar ends at about x=954
- `#57` text  - **text**: text label with empty text; its box covers the two flag emoji (rainbow flag, Palestinian flag) after 'captain acab'. Either give it the emoji as text or drop it (the black-and-red custom emoji next to it has no label)

**Patterns**

- `icon_as_button` (4): #25, #29, #30, #31
- `tab_as_link_or_button` (3): #16, #17, #18

**No label at all**

- magnifier icon inside the Search field, about (893,157)-(927,190)

## web_vue_docs_01

Vue Docs · 146 labels · Very clean: text exact, boxes tight, popup handled correctly. Two switches mistyped and one code line split.

**Major (4)**

- `#7` icon "Toggle dark mode" - **type**: 'Toggle dark mode' is a switch (pill with sun knob) typed icon; should be checkbox
- `#8` button  - **type**: the Options/Composition API toggle is a switch (pill with knob) typed button; should be checkbox
- `#111` text "count:" - **fragment**: the code line 'count: ref(0)' (clipped at the screen bottom) is split into two labels 111 and 113; every other code line is one label
- `#113` text "ref(0)" - **fragment**: 'ref(0)' is the second half of the code line 'count: ref(0)' (split across 111 and 113); should be one label

**No label at all**

- Chrome logo picture inside sponsor tile 42 (about 2445,1104-2510,1170) has no image label although every other sponsor logo has one

## osatlas_20240912_143825

LibreOffice · 148 labels · Data menu rows are good except AutoFilter (text-only box); the Styles tree is labeled inconsistently (one row label, five text-only), and the '10' font size text is missing.

**Major (3)**

- `#16` input "Font Size" - **text**: Font Size field visibly shows '10' but text is empty and no text-line label covers it (Font Name 109 has text label 145, Name Box 2 has 146)
- `#118` menu "AutoFilter" - **box**: AutoFilter menu row is boxed around its words only (464,171,533,183); every other Data menu row is the full row, this one should be about 435,164,641,189
- `#131` menu "Default" - **box**: 'Default' tree row is boxed around expander+word only (2216,249,2281,261); the selected row spans about 2209,241,2516,273

**Minor (7)**

- `#24` menu ":1.21/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.21/StatusNotifierItem', not a description of the blue 'g' tray icon
- `#38` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.72/StatusNotifierItem', not a description of the blue shield tray icon
- `#121` button "Activities" - **box**: Activities button boxed around its glyphs only (12,8,74,19); the clickable top-bar button is roughly 0,0,86,27
- `#122` icon "minimize window" - **box**: minimize box is 8x1 px around the dash glyph only, while close (124) covers the full 20x20 button; should be about 2464,35,2484,55
- `#123` icon "maximize window" - **box**: box covers only the front square of the restore glyph, not the button area
- `#129` input "Hierarchical" - **box**: combo box left edge at x=2220 cuts through the 'H' of 'Hierarchical'; the field spans about 2210,1377,2515,1410 (as labeled in 143815)
- `#140` text "Sep 12  14:38" - **text**: text has two spaces ('Sep 12  14:38'); drawn as a single gap, and 143815 transcribes the same clock with one space

**Patterns**

- `disabled_interactable` (9): #5, #7, #35, #37, #65, #86, #94, #97, #110
- `gnome_status_group` (1): #54
- `icon_as_button` (75): #0, #1, #3, #5, #8, #10, #13, #14, #15, #17, #19, #22, #23, #24, #25, #26, #29, #30, #32, #33, #34, #35, #36, #38, #39, #41, #42, #45, #46, #47, #52, #53, #56, #57, #58, #59, #60, #61, #62, #63, #64, #67, #68, #69, #71, #72, #73, #74, #75, #76, #77, #78, #79, #80, #83, #85, #86, #89, #92, #97, #99, #100, #101, #103, #106, #107, #108, #111, #112, #114, #115, #117, #119, #120, #127
- `sidebar_tab_as_checkbox` (5): #18, #28, #48, #105, #113

**No label at all**

- Styles tree rows Accent, Heading, Result, Status, Text have only plain non-interactable text labels (133-137) and no clickable row label, unlike 'Default' (131) and unlike 143815
- 'Wrap Text' toolbar button visible just right of the Data menu at about 641,130,672,165 (left of Merge and Center 56)
- top-bar clock button (only its text line 140 is labeled, non-interactable)
- spreadsheet column headers, row headers and the Select All corner have no labels
- status-bar selection-mode and document-modified icons at about 1833,1431 and 1868,1431

## osatlas_20240912_113659

LibreOffice · 128 labels · Menu rows and texts are right apart from five rows boxed on text only or as a thin strip; type conventions are mixed inside one screenshot (dock Firefox icon vs other dock buttons, tray icons as menu).

**Major (3)**

- `#105` menu "Show" - **box**: Submenu row 'Show' is boxed around its check mark and word only (423,449,480,461); the clickable row is about 415,443,725,468.
- `#106` menu "Manage..." - **box**: Submenu row 'Manage...' is boxed around its words only (444,477,508,490); the clickable row is about 415,469,725,494.
- `#107` menu "Protect..." - **box**: Submenu row 'Protect...' is boxed around its words only (445,727,506,738); the clickable row is about 415,720,725,745.

**Minor (5)**

- `#27` menu ":1.72/StatusNotifierItem" - **caption**: Caption ':1.72/StatusNotifierItem' is a raw bus identifier, not a description of the blue shield 'A' tray icon.
- `#58` menu "org.kde.StatusNotifierItem-14077-1" - **caption**: Caption 'org.kde.StatusNotifierItem-14077-1' is a raw identifier, not a description of the keyboard/input-source tray icon.
- `#102` menu "Find & Replace..." - **box**: Edit-menu row 'Find & Replace...' box is the text+shortcut strip only (142,373,408,388); the full row is about 112,367,417,392.
- `#103` menu "Direct Cursor Mode" - **box**: Row 'Direct Cursor Mode' box starts at x=142 (skips the check-mark gutter); the row starts at x=112 like its neighbours.
- `#104` menu "Record" - **box**: Submenu row 'Record' box is the text+shortcut strip only (445,424,716,436); the full row is about 415,418,725,443.

**Patterns**

- `disabled_interactable` (22): #7, #11, #19, #31, #32, #33, #38, #48, #53, #59, #61, #66, #67, #68, #69, #70, #82, #83, #85, #86, #100, #101
- `gnome_status_group` (1): #3
- `gnome_topbar_text_not_interactable` (1): #121
- `icon_as_button` (51): #0, #1, #2, #4, #5, #7, #9, #10, #12, #13, #17, #18, #22, #23, #25, #26, #27, #29, #30, #36, #39, #40, #41, #43, #44, #47, #49, #55, #58, #60, #63, #64, #65, #69, #73, #74, #77, #78, #80, #81, #84, #85, #88, #90, #91, #92, #93, #95, #96, #97, #98
- `shortcut_not_in_text` (13): #16, #19, #31, #35, #38, #61, #62, #67, #75, #86, #101, #102, #104
- `sidebar_tab_as_checkbox` (5): #8, #28, #45, #50, #79

**No label at all**

- status bar selection-mode icon at about (1862,1431) and document-modified icon at about (1892,1431)
- paragraph-style and font-name combo boxes (partly covered by the Edit menu, dropdown arrows visible at about x=427,y=147)

## osatlas_20240911_213602

LibreOffice · 120 labels · Menu rows, toolbar and dock boxes are accurate; problems are the bundled system-tray label, 1-px boxes on minimize and zoom-out, a words-only 'Find & Replace...' row, sidebar tabs typed checkbox, icon-only buttons typed 'button', and unlabeled grid header text.

**Major (3)**

- `#87` menu "Find & Replace..." - **box**: menu row boxed around its words only (142,348,435,363); should be the full row about 112,342,444,368 like its siblings
- `#91` icon "minimize" - **box**: box is 8x1 px on the dash glyph (2470,47,2478,48); minimize button should be about 2464,35,2484,55 like the close button
- `#109` icon "zoom out" - **box**: box is 9x1 px on the minus glyph (2378,1431,2387,1432); zoom-out button should be about 2376,1425,2390,1438

**Minor (4)**

- `#85` menu "Styles" - **box**: 'Styles' menu box starts at y=70 while sibling menu-bar items are y 64..89; should be 325,64,381,89
- `#86` menu "Help" - **box**: 'Help' menu box starts at y=70 while sibling menu-bar items are y 64..89; should be 605,64,652,89
- `#88` menu "Cell Protection" - **box**: 'Cell Protection' row box starts at y=425; the row is about 112,420,444,445 (25 px like its siblings)
- `#90` icon "maximize" - **box**: box is the 8x8 glyph only; restore/maximize button hit area is about 2498,35,2518,55 (close button 89 is boxed 20x20)

**Patterns**

- `disabled_interactable` (12): #8, #12, #25, #31, #40, #44, #50, #51, #57, #63, #70, #78
- `gnome_status_group` (1): #108
- `icon_as_button` (58): #0, #1, #2, #3, #4, #6, #8, #10, #11, #13, #15, #17, #18, #19, #20, #21, #23, #24, #25, #26, #27, #28, #29, #36, #37, #38, #39, #40, #42, #43, #45, #46, #47, #49, #51, #52, #53, #56, #58, #59, #61, #63, #64, #66, #68, #69, #70, #71, #72, #73, #75, #78, #79, #80, #81, #82, #92, #95
- `shortcut_not_in_text` (11): #12, #16, #30, #31, #32, #41, #44, #54, #57, #62, #87

**No label at all**

- tray icons in the top bar: blue shield indicator (about 2368,5,2384,21) and keyboard input source (about 2408,7,2423,18)
- zoom slider track/handle in the status bar (about 2392,1426,2488,1436); only its minus and plus ends are labeled
- column header letters E..AA (only 'AB' and 'AC' have text labels) and the row numbers 1..68
- visible sliver of the font name box showing 'Lib' left of the Edit menu (about 84,131,112,164)
- Activities button and clock button in the top bar (only their text lines 67 and 111 are labeled)

## osatlas_20240912_150224

LibreOffice · 140 labels · Structure is mostly sound; real errors are confined to the status bar (shifted TextEdit box, split position field); the rest are convention patterns.

**Major (3)**

- `#132` text "TextEdit: Paragraph 1, Row 1, Column 2" - **box**: box (83-343) is shifted left: it covers the separate status field 'Slide 1 of 2' plus only 'TextEdit: Paragraph 1, Row 1, Colu'; the TextEdit text actually spans about x=156-371
- `#134` text "0.00" - **fragment**: status field reads '0.00 / 2.56' as one text line; this label holds only '0.00' (the '/' is dropped) and 135 holds the rest
- `#135` text "2.56" - **fragment**: second half of the single status text '0.00 / 2.56' (see 134); should be one label

**Minor (4)**

- `#115` menu "Help" - **box**: Help menu box (585,70)-(628,89) is tighter than the other menu-bar items (y from 64, edge to edge)
- `#117` image "Slide 1 thumbnail" - **box**: Slide 1 thumbnail box includes the slide number '1' and the selection highlight, while Slide 2 (118) is boxed around the picture only
- `#121` icon "minimize window" - **box**: minimize button boxed as the 8x1 px dash glyph only, while close (123) is boxed as the full round button
- `#122` icon "maximize window" - **box**: maximize button boxed as the 8x8 px glyph only, while close (123) is boxed as the full round button

**Patterns**

- `disabled_interactable` (8): #21, #24, #34, #41, #61, #70, #77, #89
- `gnome_status_group` (1): #99
- `icon_as_button` (70): #5, #6, #7, #8, #9, #13, #15, #19, #20, #21, #22, #23, #24, #27, #28, #29, #34, #35, #36, #37, #38, #39, #41, #42, #43, #46, #47, #48, #51, #52, #54, #55, #57, #59, #60, #61, #62, #63, #64, #65, #68, #69, #70, #71, #72, #74, #75, #76, #77, #78, #79, #80, #82, #83, #85, #87, #89, #90, #91, #92, #94, #95, #100, #101, #106, #107, #110, #112, #113, #119
- `sidebar_tab_as_checkbox` (7): #17, #40, #44, #53, #104, #109, #114

**No label at all**

- dock launcher LibreOffice Writer (about 0,301,72,369)
- dock launcher Help (about 0,438,72,505)
- document close 'X' button at the right end of the menu bar (about 2542,75)
- status-bar zoom slider with - / + buttons and the fit-slide button (about x=2360-2505, y=1420-1440)
- section expander arrows left of 'Used in This Presentation' / 'Recently Used' / 'Available for Use'; also status text 'Slide 1 of 2' has no label of its own

## osatlas_20240912_150233

LibreOffice · 154 labels · Same window as 150224 with the Gallery deck open; gallery rows and items are labeled cleanly, real errors are again only in the status bar.

**Major (3)**

- `#146` text "TextEdit: Paragraph 1, Row 1, Column 2" - **box**: box (83-343) is shifted left: it covers the separate status field 'Slide 1 of 2' plus only 'TextEdit: Paragraph 1, Row 1, Colu'; the TextEdit text actually spans about x=156-371
- `#148` text "0.00" - **fragment**: status field reads '0.00 / 2.56' as one text line; this label holds only '0.00' (the '/' is dropped) and 149 holds the rest
- `#149` text "2.56" - **fragment**: second half of the single status text '0.00 / 2.56' (see 148); should be one label

**Minor (4)**

- `#131` menu "Help" - **box**: Help menu box (585,70)-(628,89) is tighter than the other menu-bar items (y from 64, edge to edge)
- `#133` image "Slide 1 thumbnail" - **box**: Slide 1 thumbnail box includes the slide number '1' and the selection highlight, while Slide 2 (134) is boxed around the picture only
- `#137` icon "minimize window" - **box**: minimize button boxed as the 8x1 px dash glyph only, while close (139) is boxed as the full round button
- `#138` icon "maximize window" - **box**: maximize button boxed as the 8x8 px glyph only, while close (139) is boxed as the full round button

**Patterns**

- `disabled_interactable` (8): #12, #48, #53, #55, #96, #110, #116, #124
- `gnome_status_group` (1): #40
- `icon_as_button` (72): #2, #3, #5, #7, #9, #11, #12, #13, #15, #16, #17, #18, #19, #20, #21, #25, #29, #30, #31, #32, #33, #35, #36, #37, #38, #41, #42, #45, #46, #48, #52, #53, #54, #55, #57, #60, #62, #67, #76, #77, #79, #81, #82, #85, #86, #87, #88, #89, #90, #91, #92, #93, #94, #95, #96, #99, #103, #106, #107, #109, #110, #113, #116, #117, #118, #119, #120, #122, #124, #128, #129, #135
- `sidebar_tab_as_checkbox` (7): #6, #50, #65, #75, #84, #114, #126

**No label at all**

- dock launcher LibreOffice Writer (about 0,301,72,369)
- dock launcher Help (about 0,438,72,505)
- document close 'X' button at the right end of the menu bar (about 2542,75)
- status-bar zoom slider with - / + buttons and the fit-slide button (about x=2360-2505, y=1420-1440)
- Gallery theme-list scrollbar (about 2503,241,2515,349) and gallery items scrollbar (about 2500,391,2512,1407); also status text 'Slide 1 of 2' has no label of its own

## osatlas_20240911_213534

LibreOffice · 132 labels · Menu, submenu, toolbar and dock boxes are accurate; problems are the bundled system-tray label, 1-px boxes on minimize and zoom-out, a words-only 'Print Preview' row, sidebar tabs typed checkbox, icon-only buttons typed 'button', and unlabeled grid header text.

**Major (3)**

- `#103` menu "Print Preview" - **box**: menu row boxed around its words only (102,550,367,565); should be the full row about 72,543,376,568 like its siblings
- `#105` icon "minimize window" - **box**: box is 8x1 px on the dash glyph (2470,47,2478,48); minimize button should be about 2464,35,2484,55 like the close button
- `#110` icon "zoom out" - **box**: box is 9x1 px on the minus glyph (2378,1431,2387,1432); zoom-out button should be about 2376,1425,2390,1438

**Minor (2)**

- `#102` menu "Help" - **box**: 'Help' menu box is 608,70,652,89 while every sibling menu-bar item is y 64..89; should be 605,64,652,89
- `#106` icon "maximize window" - **box**: box is the 8x8 glyph only; restore/maximize button hit area is about 2498,35,2518,55 (close button 107 is boxed 20x20)

**Patterns**

- `disabled_interactable` (9): #4, #17, #20, #22, #24, #25, #47, #81, #86
- `gnome_status_group` (1): #122
- `icon_as_button` (59): #0, #3, #4, #5, #10, #11, #14, #15, #16, #17, #19, #20, #21, #23, #24, #25, #27, #28, #30, #32, #36, #37, #39, #40, #41, #46, #47, #48, #49, #50, #51, #52, #54, #55, #57, #58, #59, #60, #61, #63, #67, #68, #70, #71, #72, #73, #74, #76, #78, #80, #81, #82, #84, #88, #89, #91, #93, #95, #100
- `shortcut_not_in_text` (6): #31, #38, #62, #85, #87, #103

**No label at all**

- tray icons in the top bar: blue shield indicator (about 2368,5,2384,21) and keyboard input source (about 2408,7,2423,18)
- zoom slider track/handle in the status bar (about 2392,1426,2488,1436); only its minus and plus ends are labeled
- column header letters G..AA (only 'AB' and 'AC' have text labels) and the visible row numbers 29..68
- Activities button in the top bar (only its text line 97 is labeled, non-interactable)
- clock/calendar button in the top bar (only its text line 124 is labeled)

## web_adminlte_06

AdminLTE · 133 labels · Boxes and texts are accurate. Real issues: avatar typed icon and '53%' split in two (same as web_adminlte_01).

**Major (3)**

- `#29` icon "User Image" - **type**: round user avatar photo typed icon; it is a picture, should be image
- `#92` text "53" - **fragment**: the stat reads '53%' as one number; this label holds only '53' and the superscript % is split off as label 94 - should be one text label '53%'
- `#94` text "%" - **fragment**: superscript '%' of the '53%' stat labeled on its own; merge into label 92

**Patterns**

- `glyph_as_image` (4): #46, #47, #48, #49
- `icon_as_button` (2): #4, #5
- `nav_row_as_link` (15): #12, #13, #14, #15, #16, #17, #18, #19, #20, #21, #22, #23, #24, #25, #26

**No label at all**

- the eight progress bars under the '41,410' figures (e.g. 707,1032-1052,1038 and 707,1413-1052,1419; one per bg-* / bg-gradient-* card)
- sidebar row icons and expand chevrons - none labeled

## web_bootstrap_examples_05

Bootstrap Examples · 53 labels · All on-screen labels are correct; the only errors are three check-icon labels whose elements lie below the bottom edge.

**Major (3)**

- `#13` icon "Included" - **stray**: 6px sliver (y 1794-1800) at the bottom edge for a check icon that is below the screenshot; only blank white pixels are inside the box, drop it
- `#14` icon "Included" - **stray**: 6px sliver (y 1794-1800) at the bottom edge for a check icon that is below the screenshot; nothing is drawn inside the box, drop it
- `#15` icon "Included" - **stray**: 6px sliver (y 1794-1800) at the bottom edge for a check icon that is below the screenshot; nothing is drawn inside the box, drop it

**No label at all**

- Bootstrap logo icon inside the 'Pricing example' brand link (about 504,40,584,104)

## web_draw_io_01

draw.io · 146 labels · Solid: toolbar, palette captions, format-panel checkboxes and text lines are right; issues are type conventions (menu bar, page tab), greyed toolbar icons marked interactable, and the two stepper arrows marked non-interactable.

**Major (3)**

- `#76` button "Page-1" - **type**: 'Page-1' is the page tab in the bottom tab strip, typed button (tabs are menu); its box also covers only the words (224-308) while the highlighted tab runs from about x=192 to 350
- `#101` icon  - **interactable**: up arrow of the grid-size stepper next to '10 pt' is a clickable spin button but is marked interactable=no
- `#102` icon  - **interactable**: down arrow of the grid-size stepper next to '10 pt' is a clickable spin button but is marked interactable=no

**Patterns**

- `disabled_interactable` (8): #82, #83, #84, #85, #86, #87, #88, #89
- `menubar_item_as_button` (6): #0, #1, #2, #3, #4, #5
- `palette_cell_box_inconsistent` (8): #136, #137, #138, #139, #140, #141, #142, #143
- `section_header_box_omits_arrow` (6): #10, #15, #17, #55, #56, #57

**No label at all**

- people icon inside the Share button (about 2706,36,2744,68)
- chevron of the 100% zoom combo is inside input 79 and has no icon label

## web_hugging_face_01

Hugging Face · 218 labels · Very clean: chips, list rows, per-row icons and texts all fit; only the search field type and slider handles are off.

**Major (3)**

- `#1` button  - **type**: the header search field (magnifier, placeholder 'Search models, datasets, users...', ⌘K hint) is a text field; should be input, not button
- `#30` button  - **type**: left handle of the Parameters range slider typed button; should be other (slider). Box is a 56px hit area, the drawn knob is only ~24px at its left edge (about 192,804-216,828)
- `#31` button  - **type**: right handle of the Parameters range slider typed button; should be other (slider). Box is a 56px hit area, the drawn knob is only ~24px at its right edge (about 918,804-942,828)

**Patterns**

- `icon_as_button` (1): #8


## web_hugging_face_03

Hugging Face · 281 labels · Very clean: all dataset cards, per-card icons/stat texts and filter chips fit. Same search-field and slider-handle type issues as the Models page.

**Major (3)**

- `#1` button  - **type**: the header search field (magnifier, placeholder 'Search models, datasets, users...', ⌘K hint) is a text field; should be input, not button
- `#25` button  - **type**: left handle of the 'Size (rows)' range slider typed button; should be other (slider). Box is a 56px hit area, the drawn knob is only ~24px at its left edge (about 192,744-216,768)
- `#26` button  - **type**: right handle of the 'Size (rows)' range slider typed button; should be other (slider). Box is a 56px hit area, the drawn knob is only ~24px at its right edge (about 918,744-942,768)


## web_usps_01

USPS · 77 labels · Boxes and types are right; issues are all around the ® superscripts (split into own labels or spaced) and two lines partly hidden by the red scroll button.

**Major (2)**

- `#51` text "Forever" - **fragment**: the single line 'Forever® Stamps:' is split into three text labels (51 'Forever', 55 '®', 56 'Stamps:'); should be one label
- `#56` text "Stamps:" - **fragment**: 'Stamps:' is the tail of the single line 'Forever® Stamps:' (split across 51, 55, 56); should be one label

**Minor (10)**

- `#16` link "Click-N-Ship®" - **text**: link carries text 'Click-N-Ship®' although the same words are already text labels 40/42; the link should hold it as caption like siblings 17 and 18
- `#33` text "Class Mail ® & USPS" - **box**: box starts at x=1349, about 75px inside the red scroll button 72 where the hidden 'First-' sits; the visible 'Class Mail® & USPS' starts at ~1423
- `#33` text "Class Mail ® & USPS" - **text**: drawn 'Class Mail® & USPS' with the ® directly after 'Mail'; text has an extra space ('Mail ®')
- `#34` text "Ground Advantage ®" - **text**: drawn 'Ground Advantage®'; text has an extra space before ®
- `#35` text "st Day to Ship" - **box**: box starts at x=1404, about 35px inside the red scroll button 72 that hides 'La'; visible 'st Day to Ship' starts at ~1440
- `#42` text "®" - **fragment**: the superscript ® of 'Click-N-Ship®' is labeled on its own; it belongs with text 40
- `#46` text "Priority Mail ®" - **text**: drawn 'Priority Mail®'; text has an extra space before ®
- `#55` text "®" - **fragment**: the superscript ® of 'Forever® Stamps:' is labeled on its own; it belongs in the line's label
- `#57` text "Priority Mail ® Express" - **text**: drawn 'Priority Mail® Express'; text has an extra space before ®
- `#68` text "®" - **fragment**: the superscript ® of 'Delivery®' is labeled on its own; it belongs with text 65

**Patterns**

- `icon_as_button` (1): #15


## ariaui_712_3f5f6191

LibreOffice · 105 labels · Open Tools menu rows and both toolbars are boxed and captioned well; the three disabled rows have short boxes (here typed menu/no, while the sibling Data-menu screenshot labels disabled rows as plain text - inconsistent convention).

**Major (2)**

- `#35` input "A1" - **text**: Name Box shows 'A1' but text is empty ('A1' is only in caption and no text label covers it): text should be "A1"; box also stops at x=141 and leaves out the drop-down arrow (control runs to about x=177)
- `#92` menu "Thesaurus..." - **box**: disabled menu row 'Thesaurus...': box is a 12px-high strip around the words plus the shortcut (440,145,749,157), not the menu row like its neighbours; row is about 411,139,758,164

**Minor (9)**

- `#32` other "Vertical scroll bar" - **box**: vertical scroll bar box starts at y=226 inside the blue infobar (overlapping its close X, label 86); the scroll bar really starts below the infobar at about y=246
- `#37` input "Liberation Sans" - **box**: font-name combo box: box stops at x=189 and leaves out the drop-down arrow part (combo runs to about x=225)
- `#38` input "10 pt" - **box**: font-size combo box: box stops at x=298 and leaves out the drop-down arrow part (combo runs to about x=334)
- `#83` icon "minimize window" - **box**: minimize: box is an 8x1px line on the glyph; the round window button is about 22px across
- `#84` icon "restore window" - **box**: restore: box is only the 8x8 glyph; the round window button is about 22px across
- `#85` icon "close window" - **box**: close window: box is only the 8x8 X glyph; the round window button is about 22px across
- `#93` menu "ImageMap" - **box**: disabled menu row 'ImageMap': box top is at y=248, flush with the top of the glyphs; the row is about 411,241,758,266 like its 25px neighbours
- `#94` menu "Scenarios..." - **box**: disabled menu row 'Scenarios...': box top is at y=399, flush with the top of the glyphs; the row is about 411,393,758,418 like its 25px neighbours
- `#101` text "100%" - **box**: box starts at x=1886 and cuts off the leading '1' of '100%' (x1 should be about 1880)

**Patterns**

- `gnome_status_group` (1): #1
- `icon_as_button` (2): #33, #34
- `shortcut_not_in_text` (4): #11, #12, #27, #29

**No label at all**

- formula input line at about (272,176,1848,197) and its expand chevron at (1861,186)
- sheet tab 'Sheet1' (only its text is labeled) and the four sheet-navigation arrows at (10..101, 1040..1052)
- spreadsheet column headers A..V and row headers 1..45
- infobar info icon at about (4,211,33,240) and the document close X at (1903,75)
- status-bar zoom slider with - / + buttons at about (1736..1866, 1070)

## osatlas_20240912_114248

LibreOffice · 137 labels · Same Writer window as 114242 with the Navigator deck; same gaps (New button, '12' text) plus Navigator rows boxed on their words and a sliver box on the spin minus button.

**Major (2)**

- `#21` input "Font Size" - **text**: Font Size field visibly shows '12' but text is empty and no text-line label covers it (sibling fields 36/30 have text labels 134/135)
- `#99` icon "decrease page number" - **box**: decrease-page spin button boxed as a 10x2 px sliver on the minus glyph; the button is about 2346,206,2380,237 (its sibling 100 covers the full-height + button)

**Minor (6)**

- `#24` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.72/StatusNotifierItem', not a description of the blue shield tray icon
- `#35` menu "org.kde.StatusNotifierItem-14077-1" - **caption**: caption is a raw D-Bus id 'org.kde.StatusNotifierItem-14077-1', not a description of the blue 'g' tray icon
- `#100` icon "increase page number" - **box**: increase-page spin button box starts at x=2392, cutting through the + glyph's left end; the button spans about 2380,206,2415,237
- `#119` icon "minimize window" - **box**: minimize box is 8x1 px around the dash glyph only, while close (121) covers the full 20x20 button; should be about 2464,35,2484,55
- `#120` icon "restore window" - **box**: restore box covers only the front square of the glyph (back square sticks out top-right) and not the button area
- `#122` button "Activities" - **box**: Activities button boxed around its glyphs only (12,8,74,19); the clickable top-bar button is roughly 0,0,86,27

**Patterns**

- `control_boxed_as_text` (12): #101, #102, #103, #104, #105, #106, #107, #108, #109, #110, #111, #112
- `disabled_interactable` (10): #1, #9, #17, #37, #39, #44, #51, #68, #86, #89
- `gnome_status_group` (1): #49
- `icon_as_button` (76): #0, #1, #2, #5, #6, #7, #8, #9, #10, #11, #12, #13, #15, #16, #17, #18, #22, #23, #24, #25, #26, #28, #29, #31, #32, #34, #35, #37, #38, #39, #40, #41, #42, #43, #44, #45, #46, #47, #50, #51, #52, #53, #54, #55, #56, #58, #60, #62, #63, #64, #65, #66, #68, #69, #70, #71, #72, #74, #75, #77, #78, #79, #80, #81, #82, #86, #87, #88, #89, #90, #91, #93, #94, #95, #96, #97
- `sidebar_tab_as_checkbox` (5): #19, #27, #73, #84, #85

**No label at all**

- 'New' toolbar button (document icon + dropdown) at about 84,91,128,126, left of Open (28)
- top-bar clock button (only its text line 127 is labeled, non-interactable)
- status-bar 'document modified / save' indicator icon at about 1887,1425,1899,1437 and the selection-mode icon left of it
- sidebar resize/hide handle at about 2188,755,2196,830

## osatlas_20240912_150155

LibreOffice · 135 labels · Labels that exist are accurate apart from the split status-bar text, but coverage is thin: window controls, three dock icons and the sidebar gears are unlabeled although sibling screenshots label them.

**Major (2)**

- `#129` text "0.00" - **fragment**: second half of the same "0.00 x 0.00" status-bar text line; merge with 133
- `#133` text "0.00" - **fragment**: status-bar size readout is one text line "0.00 x 0.00"; this label holds only the first "0.00" (the x is unlabeled); should be one label 1603,1426,1663,1435

**Minor (6)**

- `#36` menu ":1.21/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.21/StatusNotifierItem), not a description of the keyboard tray icon
- `#61` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.72/StatusNotifierItem), not a description of the blue shield tray icon
- `#97` menu "Help" - **box**: Help menu-bar item box (585,70,628,89) is shorter than its siblings (y 64-89)
- `#98` image "Slide 1 thumbnail" - **box**: Slide 1 thumbnail box (83,212,253,326) also takes in the slide number and selection highlight, while Slide 2 (99) is boxed around the thumbnail picture only; picture is about 108,215,249,322
- `#112` button "layout: Title, 2 Content and vertical Content" - **caption**: caption says Title, 2 Content and vertical Content, but the thumbnail is the vertical-title layout (vertical title bar on the right, two content boxes): Vertical Title, Text, Chart
- `#113` button "layout: Title and vertical Content" - **caption**: caption says Title and vertical Content, but the thumbnail is a vertical title bar on the right with one content box: Vertical Title, Vertical Text

**Patterns**

- `disabled_interactable` (13): #1, #2, #16, #20, #21, #24, #48, #50, #53, #63, #67, #81, #84
- `gnome_status_group` (1): #4
- `icon_as_button` (85): #0, #1, #2, #3, #5, #6, #7, #10, #13, #14, #15, #16, #17, #19, #20, #21, #22, #23, #24, #25, #26, #27, #30, #31, #32, #33, #34, #35, #36, #37, #38, #39, #40, #41, #42, #43, #45, #46, #47, #48, #49, #50, #51, #52, #53, #57, #58, #59, #61, #62, #63, #64, #67, #68, #70, #72, #74, #75, #76, #77, #78, #79, #80, #81, #82, #83, #84, #86, #87, #100, #101, #102, #103, #104, #105, #106, #107, #108, #109, #110, #111, #112, #113, #114, #115
- `sidebar_tab_as_checkbox` (7): #9, #18, #55, #60, #65, #66, #85

**No label at all**

- window controls minimize, maximize and close in the title bar (2470-2552, 35-55; labeled in sibling screenshots)
- close-document X below the title bar (about 2538,72,2546,80)
- sidebar settings gear (about 2529,176,2551,198) and the Slide section More Options gear (about 2499,205,2519,227)
- Firefox dock icon (about 0,29,72,97)
- LibreOffice Writer (0,301,72,369) and Help (0,438,72,505) dock icons

## web_steam_store_02

Steam Store · 84 labels · Text and links are accurate; the media strip is the weak spot (scroll arrows marked non-interactable with glyph-only boxes, slider handle unlabeled, thumbnails non-interactable).

**Major (2)**

- `#41` icon  - **interactable**: this is the scroll-left arrow button of the thumbnail strip, so it is clickable (interactable should be yes); the box also hugs only the 12px chevron, the button is about 242,1658-318,1694
- `#42` icon  - **interactable**: this is the scroll-right arrow button of the thumbnail strip, so it is clickable (interactable should be yes); the box also hugs only the 12px chevron, the button is about 1782,1658-1858,1694

**Minor (6)**

- `#0` link  - **text**: logo link draws the wordmark "STEAM" but has neither text nor caption, and no text label covers it
- `#1` link "STORE" - **box**: STORE link box runs from the top of the page (y 0-145) with about 85px of empty header above the word (word at y 86-126); invisible hit-area padding
- `#2` link "COMMUNITY" - **box**: COMMUNITY link box runs from y=0 to 145 with about 85px of empty header above the word (word at y 86-126)
- `#3` link "ABOUT" - **box**: ABOUT link box runs from y=0 to 136 with about 85px of empty header above the word (word at y 86-126)
- `#4` link "SUPPORT" - **box**: SUPPORT link box runs from y=0 to 136 with about 85px of empty header above the word (word at y 86-126)
- `#34` icon  - **box**: play badge on the video thumbnail: box covers the triangle area only (44x44); the dark circle it sits in is about 324,1548-391,1616

**Patterns**

- `clickable_image_not_interactable` (7): #33, #35, #36, #37, #38, #39, #40

**No label at all**

- thumbnail strip scrollbar handle (slider thumb) at about 320,1658-440,1694, between the two arrow buttons

## web_apple_01

Apple · 59 labels · Clean and complete; nav, product images, swatch dots and copy all fit. Only button-styled links typed link and stray spaces before footnote marks in text.

**Major (2)**

- `#15` link "Learn more" - **type**: 'Learn more' is drawn as a solid blue pill button; typed link, should be button
- `#20` link "Learn more" - **type**: 'Learn more' is drawn as a solid blue pill button; typed link, should be button

**Minor (5)**

- `#35` text "New 14 ” with M6" - **text**: drawn 'New 14″ with M6' with the inch mark tight against 14; text has an extra space and a curly quote ('New 14 ” with M6')
- `#55` text "From $2899 or $241.58/mo. for 12 mo. *" - **text**: drawn '...for 12 mo.*' with no space before the asterisk; text has 'mo. *'
- `#56` text "Apple Upgrade ◊" - **text**: drawn 'Apple Upgrade◊' with no space before the lozenge; text has 'Apple Upgrade ◊'
- `#57` text "From $1999 or $166.58/mo. for 12 mo. *" - **text**: drawn '...for 12 mo.*' with no space before the asterisk; text has 'mo. *'
- `#58` text "Apple Upgrade ◊" - **text**: drawn 'Apple Upgrade◊' with no space before the lozenge; text has 'Apple Upgrade ◊'


## osatlas_20240911_213639

LibreOffice · 127 labels · Menu, submenu, toolbar and dock boxes are accurate; problems are the bundled system-tray label, a 1-px minimize box, a words-only 'Hyperlink...' row, sidebar tabs typed checkbox, icon-only buttons typed 'button', and unlabeled grid header text.

**Major (2)**

- `#91` menu "Hyperlink..." - **box**: menu row boxed around its words only (233,398,533,413); should be the full row about 204,391,542,417 like its siblings
- `#109` icon "minimize window" - **box**: box is 8x1 px on the dash glyph (2470,47,2478,48); minimize button should be about 2464,35,2484,55 like the close button

**Minor (4)**

- `#59` input "Font Name" - **box**: Font Name box sits about 9 px inside the field on the left and right (93,134,185,160); visible field is about 84,131,195,164
- `#93` menu "Styles" - **box**: 'Styles' menu box starts at y=70 while sibling menu-bar items are y 64..89; should be 325,64,381,89
- `#94` menu "Help" - **box**: 'Help' menu box starts at y=70 while sibling menu-bar items are y 64..89; should be 605,64,652,89
- `#110` icon "restore window" - **box**: box is the 8x8 glyph only; restore button hit area is about 2498,35,2518,55 (close button 111 is boxed 20x20)

**Patterns**

- `disabled_interactable` (9): #23, #25, #26, #41, #47, #57, #58, #60, #81
- `gnome_status_group` (1): #114
- `icon_as_button` (53): #0, #2, #5, #6, #7, #10, #11, #12, #15, #16, #18, #19, #20, #21, #23, #24, #25, #28, #30, #31, #32, #33, #36, #37, #38, #39, #40, #41, #46, #47, #48, #50, #51, #55, #56, #58, #60, #61, #63, #65, #69, #70, #72, #73, #74, #76, #77, #78, #79, #80, #85, #86, #87
- `shortcut_not_in_text` (5): #42, #45, #53, #91, #92

**No label at all**

- column header letters A and F..AA (only 'AB' and 'AC' have text labels) and the row numbers 1..68
- Activities button and clock button in the top bar (only their text lines 22 and 116 are labeled)
- visible right part of the Undo toolbar button (dropdown arrow, about 542,91,567,126) and of Align Left (about 542,130,565,165) beside the Insert menu
- status-bar icons: selection mode (about 1830,1424,1848,1437) and document-modified indicator (about 1861,1423,1875,1437)

## osatlas_20240912_143815

LibreOffice · 143 labels · Sheet menu rows are boxed and transcribed well; issues are the systematic ones plus the missing '10' font-size text, a clipped title box and 1-px-tall glyph boxes.

**Major (2)**

- `#30` input "Font Size" - **text**: Font Size field visibly shows '10' but text is empty and no text-line label covers it (Font Name 26 has text label 141, Name Box 97 has 142)
- `#140` text "Activities" - **interactable**: Activities is the clickable GNOME top-bar button but is labeled as plain non-interactable text (114242/114248 label it button/yes); no button label exists for it

**Minor (4)**

- `#116` button "Minimize" - **box**: minimize box is 8x1 px around the dash glyph only, while close (118) covers the full 20x20 button; should be about 2464,35,2484,55
- `#117` button "Maximize" - **box**: box covers only the front square of the restore glyph, not the button area; caption says 'Maximize' although the window is maximized and the glyph is restore
- `#129` button "Zoom Out" - **box**: Zoom Out box is 9x1 px on the minus glyph; sibling Zoom In (131) is 9x9, should be about 2378,1427,2387,1436
- `#133` text "Untitled 1 - LibreOffice Calc" - **box**: box ends at x=1408 and leaves the final 'c' of 'Untitled 1 - LibreOffice Calc' outside; should end at about x=1416

**Patterns**

- `control_boxed_as_text` (6): #121, #122, #123, #124, #125, #126
- `disabled_interactable` (8): #17, #22, #38, #57, #59, #82, #93, #98
- `gnome_status_group` (1): #31
- `icon_as_button` (70): #1, #2, #4, #6, #7, #8, #9, #12, #17, #18, #19, #20, #23, #24, #27, #28, #29, #34, #36, #38, #39, #45, #49, #50, #52, #53, #54, #56, #57, #59, #61, #65, #66, #67, #68, #70, #71, #73, #74, #78, #79, #80, #81, #83, #84, #85, #88, #90, #91, #92, #94, #95, #96, #99, #100, #101, #102, #103, #104, #105, #110, #113, #116, #117, #118, #119, #120, #128, #129, #131
- `shortcut_not_in_text` (4): #32, #63, #86, #109
- `sidebar_tab_as_checkbox` (5): #5, #16, #43, #60, #77

**No label at all**

- top-bar clock button (only its text line 139 is labeled, non-interactable)
- spreadsheet column headers (A, B, C ...), row headers (1, 2, 3 ...) and the Select All corner at about 72,201,112,221 have no labels
- status-bar selection-mode and document-modified icons at about 1833,1431 and 1868,1431
- sidebar hide handle at about 2196,755,2204,830

## web_amazon_01

Amazon · 173 labels · Mostly accurate on a dense page. Real issues: both 'Cyber Monday Deal' link boxes sit half off their badge with duplicated text, and prices are split into fragments.

**Major (2)**

- `#30` link "Cyber Monday Deal" - **box**: link box (1180,666,1426,698) is shifted about 26 px down off the red 'Cyber Monday Deal' badge, which is drawn at about 1180,640-1426,692; its text also repeats text label 121 and should be a caption
- `#37` link "Cyber Monday Deal" - **box**: link box (1180,1374,1426,1406) is shifted about 26 px down off the red 'Cyber Monday Deal' badge, which is drawn at about 1180,1348-1426,1400; its text also repeats text label 122 and should be a caption

**Minor (4)**

- `#104` text "85W Max PD, 2 USB 3.0 & 1 USBC Data Ports, SD/TF Card Reader, for Laptops/Mac and Other Type C Devices (Charger Not" - **text**: the line is drawn ending '(Charger Not…'; the ellipsis glyph right after the box (to about x=2776) is left out of text and box
- `#113` text "85W Max PD, 1 Powered USB-C 5Gbps & 2 Powered USB-A 3.0 5Gbps Data Ports, for MacBook Pro, MacBook Air, Dell and More" - **text**: the line is drawn ending 'Dell and More…'; the ellipsis glyph right after the box (to about x=2829) is left out of text and box
- `#128` text "List:" - **fragment**: 'List: $25.99' is one line of text split into 'List:' (128) and the struck-through '$25.99' (153)
- `#129` text "List:" - **fragment**: 'List: $24.99' is one line of text split into 'List:' (129) and the struck-through '$24.99' (154)

**Patterns**

- `icon_as_button` (4): #4, #6, #12, #18
- `price_parts_split` (6): #107, #116, #123, #124, #126, #127

**No label at all**

- US flag picture left of 'EN' (about 2123,54-2166,85)
- cart icon in the Cart link (about 2706,30-2790,90)
- location pin icon left of 'Delivering to Cambridge' (about 270,54-300,88)
- hamburger icon left of nav 'All' (about 40,146-74,172)
- green leaf icon in the 'Carbon impact' row (about 1192,1654-1222,1690)

## web_mui_dashboard_01

MUI Dashboard · 183 labels · Dense dashboard labeled accurately; issues are confined to the bottom-edge sliver and the tree row hidden under the cookie popup.

**Major (2)**

- `#19` menu "Contact" - **text**: tree row 'Contact' is mostly covered by the cookie popup (only the dot and 'Con' at the left are visible) yet text is the full 'Contact', which is also carried by text label 163; text should be empty with caption 'Contact', and the box (1509-1887) runs ~320px under the popup
- `#40` image  - **stray**: 3px-high sliver (y 1077-1080) at the bottom edge of the screenshot; the sparkline it stands for is off-screen, only the cell's top border line is visible

**Minor (4)**

- `#5` input  - **box**: project selector box (25-214) is inset ~13px on each side from the drawn select frame (about 12,68-227,124) and cuts through its own unfold arrow (22)
- `#15` input "Search…" - **box**: search field boxed as the inner text area only (1548-1704 x 73-93); the drawn field frame is about 1508,66-1716,100 including the magnifier
- `#24` icon "Riley Carter" - **type**: user avatar photo typed icon; it is a picture, image fits better
- `#163` text "Cont" - **text**: text 'Cont' but only 'Con' is legible before the cookie popup edge at x~1564; box runs to 1591, ~27px under the popup

**Patterns**

- `nav_row_as_button` (7): #6, #7, #8, #9, #10, #11, #12


## osatlas_20240911_171523

LibreOffice · 130 labels · Boxes and captions are mostly accurate; main problems are the bundled system-tray label, glyph-tight window-control/Hyperlink boxes, sidebar tabs typed checkbox, and all icon-only toolbar/dock buttons typed 'button'.

**Major (2)**

- `#101` menu "Hyperlink..." - **box**: menu row boxed around its words only (234,373,438,388); should be the full row 204,366,447,392 like its siblings
- `#104` icon "minimize window" - **box**: box is 8x1 px on the dash glyph (2470,47,2478,48); minimize button should be about 2464,35,2484,55 like the close button

**Minor (3)**

- `#64` menu ":1.72/StatusNotifierItem" - **caption**: caption ':1.72/StatusNotifierItem' is a D-Bus id, not a description; the element is a blue shield tray icon
- `#105` icon "restore window" - **box**: box is the 8x8 glyph only; restore button hit area is about 2498,35,2518,55 (close button 106 is boxed 20x20)
- `#108` button "Activities" - **box**: button boxed around its glyphs only (12,8,74,19); the Activities button is the whole top-bar corner, about 0,0,86,27

**Patterns**

- `disabled_interactable` (14): #3, #13, #21, #26, #29, #31, #46, #47, #54, #60, #62, #84, #88, #97
- `gnome_status_group` (1): #7
- `icon_as_button` (57): #1, #2, #3, #11, #13, #14, #15, #17, #20, #21, #22, #23, #26, #27, #28, #29, #30, #31, #32, #34, #35, #36, #39, #40, #43, #46, #47, #48, #49, #53, #56, #58, #60, #62, #65, #69, #70, #71, #72, #73, #75, #76, #77, #78, #81, #82, #83, #84, #86, #87, #88, #89, #93, #95, #96, #97, #98
- `shortcut_not_in_text` (2): #33, #101

**No label at all**

- page 1 thumbnail in the Pages panel (about 131,175,204,362)
- clock/calendar button in the top bar (only its text line 110 is labeled, non-interactable)
- collapse arrow left of the 'Page' section header in the sidebar (about 2178,167,2190,181)
- status-bar icons: document-modified/save indicator (about 2300,1423,2314,1437) and fit-page (about 2352,1422,2368,1438)
- sidebar/pages panel collapse handles on the splitters (about 314,737,322,810 and 2163,737,2171,810)

## web_docker_hub_04

Docker Hub · 102 labels · Good overall: boxes, text lines and icons are right; only the two tabs typed link and three inline links that repeat the words of their text line. Search pill 2 is typed button (DOM) though drawn as a search field - owner's call.

**Major (2)**

- `#12` link "Overview" - **type**: 'Overview' is the selected tab of the Overview/Tags tab strip (underline indicator), typed link; brief puts tabs under menu
- `#13` link "Tags" - **type**: 'Tags' is a tab in the tab strip, typed link; brief puts tabs under menu

**Minor (3)**

- `#19` link "Server Fault" - **text**: link carries text 'Server Fault' while text line 64 (', Server Fault') already holds the same words; should be caption like link 18
- `#20` link "Unix & Linux" - **text**: link carries text 'Unix & Linux' while text line 68 (', Unix & Linux') already holds the same words; should be caption like link 18
- `#21` link "Stack Overflow" - **text**: link carries text 'Stack Overflow' while text line 72 (', or Stack Overflow') already holds the same words; should be caption like link 18

**No label at all**

- external-link icons after most inline links are unlabeled although 36/37/38 are: after docker/hub-feedback#238 (about 1750,896,1780,924), docker/roadmap#475 (432,936,462,964), the PostgreSQL Docker Community (672,1146,700,1174), the Docker Community Slack, Server Fault, Unix & Linux, Stack Overflow (y 1274-1302)
- chevron of the 'Recent tags' dropdown (about 2335,985,2365,1012) has no icon label

## web_rust_docs_01

Rust Docs · 95 labels · Sidebar rows, code lines and toolbar are right; issues are confined to the page header (breadcrumb links with duplicated text, split 'Since' line).

**Major (2)**

- `#24` link "std" - **text**: Breadcrumb link carries text 'std' that is already inside text label 64 ('std::vec'); should be caption only (as link 32 'Source' does). Box is also too tall: y 20-82 vs glyphs 30-68, reaching into the 'Struct Vec' heading.
- `#25` link "vec" - **text**: Breadcrumb link carries text 'vec' that is already inside text label 64 ('std::vec'); should be caption only. Box is also too tall: y 20-82 vs glyphs 30-68, reaching into the 'Struct Vec' heading.

**Minor (3)**

- `#0` link "std" - **box**: Sidebar crate link 'std' box (90-390 x 28-97) overlaps the right 38px of the Rust logo and runs 180px past the word; the drawn 'std' is at 144-207.
- `#92` text "Since" - **fragment**: 'Since' is the first word of the single line 'Since 1.0.0 · Source' but is split off from label 94; should be one text line.
- `#94` text "1.0.0 · Source" - **fragment**: '1.0.0 · Source' is the rest of the single line 'Since 1.0.0 · Source' (label 92 holds 'Since'); should be one text line starting at x=490.

**Patterns**

- `icon_as_button` (2): #26, #35

**No label at all**

- sidebar resize handle (dotted grip at about 402-418, 882-918)

## web_home_depot_01

Home Depot · 78 labels · Clean overall; main errors are the Feedback tab typed as image and the promo card split into two links.

**Major (2)**

- `#32` link  - **fragment**: right-hand strip of promo card 30 below the Details button (cuts through the washer picture); not a separate element, it is the same card link as 30
- `#36` image  - **type**: the vertical 'Feedback' side tab (icon + rotated word 'Feedback') is a clickable button, not a non-interactable image; should be button, interactable=yes, text 'Feedback'

**Minor (2)**

- `#26` link  - **box**: box is ~14px wider than the rounded card on the right (card ends ~x=770, box 784); same looseness on 25 right edge
- `#30` link  - **box**: card link box stops at x=2658 but the rounded promo card runs to about x=2812 (the rest is split off as label 32)

**Patterns**

- `icon_as_button` (1): #33

**No label at all**

- 'BUY MORE' banner text at about (118,1720)-(316,1760) in the bottom banner (the 'BLACK FRIDAY' hero text got a label, this one did not)

## web_hugging_face_04

Hugging Face · 226 labels · Clean on cards, badges and header; issues are the search field type, the clipped 'Image Edi' category and bottom-edge clipped titles.

**Major (2)**

- `#1` button  - **type**: the header search field (magnifier, placeholder 'Search models, datasets, users...', ⌘K hint) is a text field; should be input, not button
- `#218` text "Image Edi" - **box**: text says 'Image Edi' but the box (2538-2606) covers only the word 'Image'; the faded, clipped 'Edi' continues to about x=2650

**Minor (2)**

- `#107` text "Preview [NEW]" - **text**: 'Preview [NEW]' is cut off by the bottom edge of the screenshot: only the top 17px of the line is visible, text is barely readable from the image
- `#198` text "Image Editor" - **text**: 'Image Editor' is cut off by the bottom edge of the screenshot: only the top 17px of the glyphs is visible, text cannot really be read from the image

**Patterns**

- `disabled_interactable` (1): #18
- `emoji_not_in_text` (8): #101, #103, #133, #136, #161, #164, #192, #195

**No label at all**

- the category shortcuts under the prompt box (Reachy, Image Generation, Video Generation, Text Generation, Language Translation, Speech Synthesis, 3D Modeling, Music Generation, Object Detection, Text Analysis) are clickable tiles but have no interactable label; only their icon (interactable=no) and caption text are labeled

## web_adminlte_02

AdminLTE · 150 labels · Clean: mail rows, checkboxes, stars, toolbar icons and texts all fit. Only the avatar type, the Compose button type and one off-centre icon box.

**Major (2)**

- `#29` link "Compose" - **type**: 'Compose' is drawn as a full-width solid blue button; typed link, should be button
- `#64` icon "User Image" - **type**: round user avatar photo typed icon; it is a picture, should be image

**Minor (1)**

- `#136` icon "search mail" - **box**: box sits off-centre on the magnifier glyph (2798,281,2842,324); the blue search button it belongs to spans about 2782,280,2844,341

**Patterns**

- `icon_as_button` (2): #4, #5
- `nav_row_as_link` (24): #12, #13, #14, #15, #16, #17, #18, #19, #20, #21, #22, #23, #24, #25, #26, #27, #31, #32, #33, #34, #35, #37, #38, #39

**No label at all**

- AdminLTE logo picture in the brand bar (about 42,20-108,88)
- folder row icons: inbox tray, envelope, file, filter, trash (x about 548-580 in rows 31-35)
- coloured circle icons in the Labels rows 37-39
- sidebar row icons and expand chevrons - none labeled

## web_bing_01

Bing · 64 labels · Good overall: result links, titles, snippet lines and header icons are right; three individual errors.

**Major (2)**

- `#23` link  - **fragment**: 12px-tall sliver (y 1788-1800) of a search-result header that is otherwise below the bottom edge of the screenshot; nothing recognisable is visible, drop it
- `#24` icon  - **interactable**: the '+' at the left of the search box is drawn as a round button (circle about 332,56,404,128) but is marked interactable=no; should be yes, and the box covers only the plus glyph rather than the round button

**Minor (1)**

- `#40` text "Home | SCREEN SPE USA , LLC" - **text**: text has a stray space before the comma: drawn 'Home | SCREEN SPE USA, LLC', label says 'USA , LLC'

**No label at all**

- Rewards medal icon inside the Rewards link (about 2608,62,2672,126)
- AI Mode icon at the left of the 'AI Mode' tab (about 452,180,486,216)

## web_desmos_02

Desmos · 100 labels · Keypad keys, tabs and math glyph text are all correct; only the backspace and enter keys are boxed as glyphs instead of keys.

**Major (2)**

- `#97` icon "backspace" - **box**: backspace is boxed around its small glyph only (31x22px); the grey key it sits on spans about 1854,1284-2028,1356 and has no other label, unlike sibling keys 35/36 which are boxed as whole keys
- `#98` icon "enter" - **box**: enter is boxed around its small arrow glyph only (40x20px); the blue key it sits on spans about 1794,1364-2028,1436 and has no other label

**Minor (1)**

- `#0` link  - **box**: home link box (y 42-78) is shifted down against the desmos logo it wraps (image 51, y 22-72): cuts off the top ~20px of the wordmark

**Patterns**

- `disabled_interactable` (3): #16, #17, #18


## web_youtube_02

YouTube · 79 labels · Good overall; filter chips boxed as text and the chapters line split in two.

**Major (2)**

- `#75` text "How small is "tiny" in the conte…" - **fragment**: 'How small is "tiny" in the conte…' is the tail of the single chapters line that starts in label 78; should be one label
- `#78` text "7 chapters What is Machine Learning (ML)? | What is Tiny ML? |" - **fragment**: the single chapters line '7 chapters  What is Machine Learning (ML)? | What is Tiny ML? | How small is "tiny" in the conte…' is split into two text labels (78 and 75); should be one

**Minor (1)**

- `#1` link  - **box**: logo link box (112,0)-(358,112) is much looser than the YouTube logo it wraps (image 23 at 144,36-330,76) and runs to the top screen edge

**Patterns**

- `control_boxed_as_text` (5): #43, #44, #45, #46, #47

**No label at all**

- chapter preview thumbnail at the left of the chapters row (about 1576,1728-1680,1784) has no image label

## web_bootstrap_examples_02

Bootstrap Examples · 51 labels · Clean form labeling: inputs, placeholders, field labels and cart lines are right; only the two select dropdowns are typed button instead of input.

**Major (2)**

- `#8` button "Choose..." - **type**: Country 'Choose...' is a select dropdown (combo box with chevron), typed button; brief puts combo boxes under input
- `#9` button "Choose..." - **type**: State 'Choose...' is a select dropdown (combo box with chevron), typed button; brief puts combo boxes under input


## osatlas_20240912_143845

LibreOffice · 141 labels · Font dropdown rows are boxed well; issues are short B/I/U boxes, omitted script samples, the missing Help dock launcher and the inconsistently labeled Styles tree.

**Major (1)**

- `#126` menu "Default" - **box**: 'Default' tree row is boxed around expander+word only (2216,249,2281,261); the selected row spans about 2209,241,2516,273

**Minor (12)**

- `#43` menu ":1.21/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.21/StatusNotifierItem', not a description of the blue 'g' tray icon
- `#94` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.72/StatusNotifierItem', not a description of the blue shield tray icon
- `#109` input "iberation Sans" - **text**: text is 'iberation Sans' but the scrolled, selected field shows only 'beration Sans' with the 'b' half clipped; no 'i' is drawn
- `#111` button "Bold" - **box**: Bold box starts at y=139, cutting off the top 9 px of the button; siblings in this row are y 130-165 (should be 329,130,362,165)
- `#112` button "Italic" - **box**: Italic box starts at y=139, cutting off the top 9 px of the button; should be 362,130,395,165
- `#113` button "Underline" - **box**: Underline box starts at y=138, cutting off the top 8 px of the button; should be 395,130,428,165
- `#114` menu "Help" - **box**: Help menu box starts at y=70 while every other menu-bar item starts at y=64; should be 605,64,652,89
- `#117` button "Activities" - **box**: Activities button boxed around its glyphs only (12,8,74,19); the clickable top-bar button is roughly 0,0,86,27
- `#118` icon "minimize window" - **box**: minimize box is 8x1 px around the dash glyph only, while close (120) covers the full 20x20 button; should be about 2464,35,2484,55
- `#119` icon "maximize window" - **box**: box covers only the front square of the restore glyph, not the button area
- `#124` input "Hierarchical" - **box**: combo box left edge at x=2220 cuts through the 'H' of 'Hierarchical'; the field spans about 2210,1377,2515,1410 (as labeled in 143815)
- `#135` text "Sep 12  14:38" - **text**: text has two spaces ('Sep 12  14:38'); drawn as a single gap, and 143815 transcribes the same clock with one space

**Patterns**

- `disabled_interactable` (6): #12, #41, #47, #66, #74, #86
- `font_preview_sample_not_in_text` (8): #6, #44, #50, #53, #61, #62, #78, #99
- `gnome_status_group` (1): #57
- `icon_as_button` (82): #0, #1, #3, #4, #5, #7, #8, #9, #10, #11, #12, #13, #15, #16, #17, #18, #20, #21, #22, #25, #26, #27, #28, #29, #30, #31, #33, #34, #36, #37, #38, #39, #40, #41, #42, #43, #45, #46, #47, #48, #49, #51, #52, #54, #56, #58, #59, #63, #64, #65, #66, #68, #69, #71, #72, #73, #74, #75, #79, #80, #81, #82, #83, #84, #86, #87, #88, #89, #94, #97, #101, #102, #103, #104, #105, #106, #107, #111, #112, #113, #116, #122
- `sidebar_tab_as_checkbox` (5): #14, #19, #24, #76, #93

**No label at all**

- Help dock launcher at 0,437,72,505 (labeled in every sibling screenshot, absent here)
- Styles tree rows Accent, Heading, Result, Status, Text have only plain non-interactable text labels (128-132) and no clickable row label, unlike 'Default' (126)
- scrollbar of the open font dropdown at about 417,159,429,478
- top-bar clock button (only its text line 135 is labeled, non-interactable)
- spreadsheet column headers, row headers and cells have no labels

## web_kaggle_02

Kaggle · 95 labels · Good overall; same cookie-banner issues as kaggle_01 (button boxed as text, cards extending under the banner), plus slightly loose badge boxes.

**Major (1)**

- `#85` button "OK, Got it." - **box**: 'OK, Got it.' button box is drawn around its words only (identical to text label 94); the grey pill button is about 2687,1730-2856,1776

**Minor (12)**

- `#9` input "Search" - **box**: search field box starts at x=715, after the magnifier, and is taller than the pill; the drawn field is the whole pill, about 608,17-2305,111
- `#16` input "Search competitions" - **box**: 'Search competitions' field box starts at x=714, after the magnifier; the drawn field starts at the pill's left edge, about x=608
- `#23` button  - **box**: the 'Community' filter card is covered by the white scroll overlay from about x=2712; box runs to 2784 over the covered part
- `#38` icon  - **box**: box is 96x96 but the round 'k' badge is ~72px (about 654,1585-726,1657); 12px loose on every side
- `#40` icon  - **box**: box is 96x96 but the round 'k' badge is ~72px (about 1210,1585-1282,1657); 12px loose on every side
- `#42` icon  - **box**: box is 96x96 but the round 'k' badge is ~72px (about 1766,1585-1838,1657); 12px loose on every side
- `#44` icon  - **box**: box is 96x96 but the round 'k' badge is ~72px (about 2322,1585-2394,1657); 12px loose on every side
- `#79` text "Commu" - **box**: text 'Commu' is right (rest of 'Community' is hidden by the white scroll overlay) but the box runs on to x=2764 over the hidden part; visible glyphs end at about x=2712
- `#25` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at the banner top, about y=1706
- `#26` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706
- `#27` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706
- `#28` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706


## osatlas_20240911_213512

LibreOffice · 127 labels · Menu rows and toolbar boxes are accurate; problems are the bundled system-tray label, glyph-tight window controls, loose dock-icon boxes, sidebar tabs typed checkbox, icon-only buttons typed 'button', and almost all grid header text unlabeled.

**Major (1)**

- `#110` icon "minimize window" - **box**: box is 8x1 px on the dash glyph (2470,47,2478,48); minimize button should be about 2464,35,2484,55 like the close button

**Minor (11)**

- `#97` menu "Print Preview" - **box**: 'Print Preview' row box ends at y=562 and cuts the text descenders; row is about 72,543,376,568
- `#98` menu "Help" - **box**: 'Help' menu box starts at y=70 while every sibling menu-bar item is 64..89; should be 605,64,652,89
- `#101` icon "Firefox web browser" - **box**: Firefox dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#102` icon "Thunderbird Mail" - **box**: Thunderbird dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#103` icon "Files" - **box**: Files dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#104` icon "Rhythmbox" - **box**: Rhythmbox dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#105` icon "LibreOffice Writer" - **box**: Writer dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#106` icon "Ubuntu Software" - **box**: Ubuntu Software dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#107` icon "Help" - **box**: Help dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#108` icon "Visual Studio Code" - **box**: VS Code dock icon box is neither the picture nor the dock cell: it runs to the dock edge x=72 and the full 68px cell height (picture is about 46x46, cell is x 0..72)
- `#111` icon "restore window" - **box**: box is the 8x8 glyph only; restore button hit area is about 2498,35,2518,55 (close button 112 is boxed 20x20)

**Patterns**

- `disabled_interactable` (9): #4, #33, #47, #55, #60, #71, #89, #90, #94
- `gnome_status_group` (1): #116
- `icon_as_button` (59): #1, #3, #6, #7, #11, #12, #14, #15, #17, #19, #20, #21, #25, #29, #30, #32, #33, #34, #35, #36, #38, #40, #43, #44, #45, #46, #47, #48, #49, #50, #51, #52, #54, #55, #56, #59, #61, #63, #65, #68, #70, #71, #72, #74, #75, #78, #79, #80, #82, #83, #85, #87, #88, #89, #90, #91, #92, #94, #96
- `shortcut_not_in_text` (6): #2, #13, #27, #62, #93, #97

**No label at all**

- column header letters D..AA (only 'AB' and 'AC' have text labels) and the visible row numbers 29..68
- Activities button in the top bar (only its text line 53 is labeled, non-interactable)
- clock/calendar button in the top bar (only its text line 118 is labeled)
- status-bar icons: selection mode (about 1830,1424,1848,1437) and document-modified indicator (about 1861,1423,1875,1437)

## ariaui_600_f43e7ace

LibreOffice · 106 labels · Open Data menu rows and both toolbars are boxed and captioned well. The four disabled menu rows (99, 104, 102, 105) are text-only labels with no menu label, unlike the enabled rows - not flagged, owner's convention.

**Major (1)**

- `#32` input "A1" - **text**: Name Box shows 'A1' but text is empty ('A1' is only in caption and no text label covers it): text should be "A1"; box also stops at x=141 and leaves out the drop-down arrow (control runs to about x=177)

**Minor (8)**

- `#29` other "Vertical scroll bar" - **box**: vertical scroll bar box starts at y=226 inside the blue infobar (overlapping its close X, label 86); the scroll bar really starts below the infobar at about y=246
- `#34` input "Liberation Sans" - **box**: font-name combo box: box stops at x=189 and leaves out the drop-down arrow part (combo runs to about x=225)
- `#35` input "10 pt" - **box**: font-size combo box: box stops at x=298 and leaves out the drop-down arrow part (combo runs to about x=334)
- `#83` icon "minimize window" - **box**: minimize: box is an 8x1px line on the glyph; the round window button is about 22px across
- `#84` icon "restore window" - **box**: restore: box is only the 8x8 glyph; the round window button is about 22px across
- `#85` icon "close window" - **box**: close window: box is only the 8x8 X glyph; the round window button is about 22px across
- `#98` text "100%" - **box**: box starts at x=1886 and cuts off the leading '1' of '100%' (x1 should be about 1880)
- `#105` text "Text to Columns..." - **box**: box ends at x=502 and cuts off the last two dots of 'Text to Columns...' (text ends at about x=510)

**Patterns**

- `gnome_status_group` (1): #1
- `icon_as_button` (2): #30, #31
- `shortcut_not_in_text` (1): #13

**No label at all**

- formula input line at about (272,176,1848,197) and its expand chevron at (1861,186)
- sheet tab 'Sheet1' (only its text is labeled) and the four sheet-navigation arrows at (10..101, 1040..1052)
- spreadsheet column headers A..V and row headers 1..45
- infobar info icon at about (4,211,33,240) and the document close X at (1903,75)
- status-bar zoom slider with - / + buttons at about (1736..1866, 1070)

## ariaui_259_cb5e5490

Firefox · 68 labels · Page content and the open gear menu are labelled correctly; remaining errors are the systematic ones (icon-only buttons and the tab typed button, grouped status icons).

**Major (1)**

- `#37` image "Info" - **type**: 16px info 'i' glyph typed image; it is an icon

**Minor (7)**

- `#15` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#43` menu "Recommendations" - **box**: sidebar category row 'Recommendations' boxed around its icon and word only; the clickable row spans the sidebar (about x=35-279, 48px tall, as labelled on the Settings page)
- `#44` menu "Extensions" - **box**: sidebar category row 'Extensions' boxed around its icon and word only; the clickable row spans the sidebar (about x=35-279, 48px tall, as labelled on the Settings page)
- `#45` menu "Themes" - **box**: sidebar category row 'Themes' boxed around its icon and word only; the clickable row spans the sidebar (about x=35-279, 48px tall, as labelled on the Settings page)
- `#46` menu "Plugins" - **box**: sidebar category row 'Plugins' boxed around its icon and word only; the clickable row spans the sidebar (about x=35-279, 48px tall, as labelled on the Settings page)
- `#47` menu "Languages" - **box**: sidebar category row 'Languages' boxed around its icon and word only; the clickable row spans the sidebar (about x=35-279, 48px tall, as labelled on the Settings page)
- `#51` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 41

**Patterns**

- `gnome_status_group` (1): #42
- `icon_as_button` (14): #0, #1, #2, #3, #4, #5, #6, #7, #11, #12, #13, #14, #15, #21
- `tab_as_link_or_button` (1): #48

**No label at all**

- notification bell icon in the top bar right of the clock (~1010,5,1032,22)
- magnifier search button at the right end of the 'Search addons.mozilla.org' field (~951,138,967,156)
- clock/date menu button: only a non-interactable text label 65 exists for the clickable clock

## ariaui_505_63f1c6ac

LibreOffice · 74 labels · Dialog (radios, buttons, preview, texts) is labeled correctly; errors are the infobar text typed as input, icon-only buttons typed button, loose/tight boxes, and a large unlabeled layer (toolbars, sidebar icons, tree rows).

**Major (1)**

- `#17` input "Help us make LibreOffice even better!" - **type**: infobar message 'Help us make LibreOffice even better!' is a static text line, not an input: should be type text, interactable no, box on the glyphs only (about 41,180,292,196) instead of the 1318px-wide strip

**Minor (7)**

- `#13` other "Vertical scroll bar" - **box**: vertical scroll bar box starts at y=182 inside the blue infobar (overlapping its close X); the scroll bar really starts below the infobar at about y=207
- `#16` checkbox "Show previews" - **box**: 'Show previews' checkbox box runs the full sidebar width (to x=1864); the checkbox plus its label ends at about x=1650, the rest is empty space
- `#19` input "Default Paragraph Styl" - **box**: paragraph-style combo box: box stops at x=170 and leaves out the drop-down arrow part (combo runs to about x=205)
- `#20` input "Liberation Serif" - **box**: font-name combo box: box stops at x=465 and leaves out the drop-down arrow part (combo runs to about x=500)
- `#21` input "12 pt" - **box**: font-size combo box: box stops at x=574 and leaves out the drop-down arrow part (combo runs to about x=610)
- `#34` icon "close dialog" - **box**: box is only the 8x8 X glyph; the round dialog close button is about 22px across
- `#69` text "0 words, 0 characters" - **box**: box starts at 'words' and cuts off the leading '0' of '0 words, 0 characters' (x1 should be about 322, not 332)

**Patterns**

- `gnome_status_group` (1): #1
- `icon_as_button` (2): #14, #15

**No label at all**

- every button of the Standard and Formatting toolbars (New, Open, Save, Print, Undo, Bold, Italic, Underline, alignment, lists ...) and the Writer window controls (minimize, maximize, close)
- Styles deck toolbar icons at y about 220: Paragraph, Character, Frame, Page, List, Table styles, Fill Format Mode, New Style; plus the deck close X at (1859,180)
- the style tree rows themselves (clickable rows and their expander arrows) have only text labels; the 'Horizontal Line' row at (1565,567) has no label at all
- 'Hierarchical' filter combo box at about (1526,1018,1864,1050) - only its text is labeled
- infobar close X at about (1497,187); sidebar tab icons on the right edge; status-bar zoom slider and view-layout icons

## ariaui_513_cd4bb223

LibreOffice · 37 labels · Small dialog is labeled correctly (title, message, three buttons with their text lines); remaining errors are the same main-window ones as the sibling Writer screenshots, plus the unlabeled toolbar layer.

**Major (1)**

- `#15` input "Help us make LibreOffice even better!" - **type**: infobar message 'Help us make LibreOffice even better!' is a static text line, not an input: should be type text, interactable no, box on the glyphs only (about 41,180,292,196) instead of the 1680px-wide strip

**Minor (7)**

- `#13` other "Vertical scroll bar" - **box**: vertical scroll bar box starts at y=182 inside the blue infobar (overlapping its close X); the scroll bar really starts below the infobar at about y=207
- `#17` input "Default Paragraph Styl" - **box**: paragraph-style combo box: box stops at x=170 and leaves out the drop-down arrow part (combo runs to about x=205)
- `#18` input "Liberation Serif" - **box**: font-name combo box: box stops at x=465 and leaves out the drop-down arrow part (combo runs to about x=500)
- `#19` input "12 pt" - **box**: font-size combo box: box stops at x=574 and leaves out the drop-down arrow part (combo runs to about x=610)
- `#23` icon "close dialog" - **box**: box is only the 8x8 X glyph; the round dialog close button is about 22px across
- `#33` text "100%" - **box**: box starts at x=1886 and cuts off the leading '1' of '100%' (x1 should be about 1880)
- `#34` text "0 words, 0 characters" - **box**: box starts at 'words' and cuts off the leading '0' of '0 words, 0 characters' (x1 should be about 322, not 332)

**Patterns**

- `gnome_status_group` (1): #1
- `icon_as_button` (1): #14

**No label at all**

- every button of the Standard and Formatting toolbars (New, Open, Save, Print, Undo, Bold, Italic, Underline, alignment, lists ...) - none is labeled
- Writer window controls: minimize, maximize, close (top right, y about 45) and the document close X below them
- infobar close X at about (1858,187) and the blue info icon at its left end
- sidebar deck icons on the right edge (Properties, Styles, Gallery, Navigator, Page, Style Inspector)
- status-bar zoom slider with - / + buttons and the view-layout icons (bottom right)

## osatlas_20240911_214641

LibreOffice · 130 labels · Menu and submenu rows are full-width and texts correct except one text-only row box (87); toolbar boxes for 93-100 are a few px tighter than their neighbours but on the right buttons; typing of icon-only controls is systematic button/checkbox.

**Major (1)**

- `#87` menu "Protect Sheet..." - **box**: Tools-menu row 'Protect Sheet...' is boxed around its words only (513,475,615,487); the clickable row is about 483,469,830,494 like its neighbours.

**Minor (7)**

- `#85` menu "Automatic Spell Checking" - **box**: Row 'Automatic Spell Checking' box is only 15 px tall (491,120,821,135); the full menu row is about 483,114,830,139.
- `#89` menu "Styles" - **box**: Menu-bar item 'Styles' box starts at y=70 while every other menu-bar item starts at y=64.
- `#90` menu "Help" - **box**: Menu-bar item 'Help' box starts at y=70 while the other menu-bar items start at y=64.
- `#114` button "LibreOffice Writer" - **box**: Dock icon box (starts x=4) also takes in the orange running-indicator dot left of the Writer icon.
- `#117` button "Visual Studio Code" - **box**: Dock icon box (starts x=4) also takes in the orange running-indicator dot left of the VS Code icon.
- `#119` text "Untitled 2 - LibreOffice Calc" - **box**: Title text box ends at x=1408 and clips the final 'c' of 'Calc' (glyphs run to about x=1416).
- `#126` text "100%" - **box**: '100%' box starts at x=2526 and clips the leading '1' (glyphs start at about x=2520).

**Patterns**

- `disabled_interactable` (3): #34, #57, #71
- `gnome_topbar_text_not_interactable` (2): #29, #127
- `icon_as_button` (67): #1, #2, #4, #5, #6, #7, #9, #11, #13, #22, #23, #26, #30, #35, #39, #42, #43, #44, #45, #46, #47, #48, #49, #50, #51, #54, #55, #58, #63, #66, #67, #68, #69, #70, #73, #75, #78, #79, #80, #81, #82, #91, #92, #93, #94, #95, #96, #97, #98, #99, #100, #101, #102, #103, #104, #106, #107, #109, #110, #111, #112, #113, #114, #115, #116, #117, #118
- `shortcut_not_in_text` (6): #34, #52, #53, #56, #64, #85
- `sidebar_tab_as_checkbox` (5): #15, #25, #38, #77, #105

**No label at all**

- top-bar tray app indicator icon at about (2377,13)
- top-bar keyboard input-source icon at about (2415,13)
- top-bar system menu (network, volume, power) at about (2453..2545, 13)
- status bar selection-mode icon at about (1832,1431) and document-modified icon at about (1868,1431)
- column headers A..AA and row headers (only AB and AC have text labels)

## web_squarespace_01

Squarespace · 49 labels · Good overall: nav, checkboxes, filter labels and template cards are correct; one wrapped line carries a word from the next line.

**Major (1)**

- `#31` text "Explore customizable website templates or get tailored, AI-powered" - **text**: line is drawn as "Explore customizable website templates or get tailored, AI-" (hyphen break); text adds "powered", which is drawn on the next line and already in label 48

**Minor (7)**

- `#0` link  - **text**: logo link draws the wordmark "SQUARESPACE" but has neither text nor caption, and no text label covers it
- `#1` button "PRODUCTS" - **box**: nav button box is the full 160px header height (y 0-160) around a 36px word plus chevron; visible element is roughly 1075,62-1268,98
- `#2` button "SOLUTIONS" - **box**: nav button box is the full 160px header height (y 0-160) around a 36px word plus chevron; visible element is roughly 1332,62-1533,98
- `#3` button "RESOURCES" - **box**: nav button box is the full 160px header height (y 0-160) around a 36px word plus chevron; visible element is roughly 1597,62-1805,98
- `#4` link "LOG IN" - **box**: LOG IN link box is 120px tall (y 20-140) around a 36px word; invisible hit-area padding above and below
- `#30` text "template yours with ease." - **box**: headline line box starts about 25px above the glyphs, overlapping label 32's descender zone; tighten to the glyphs (roughly y 395-500)
- `#32` text "Make any website" - **box**: headline line box has about 25px of empty space above the glyphs and overlaps label 30 by 24px (y 370-394); tighten to the glyphs


## web_kaggle_01

Kaggle · 84 labels · Good overall; the cookie-banner button is boxed as text and the dataset cards extend under the banner.

**Major (1)**

- `#71` button "OK, Got it." - **box**: 'OK, Got it.' button box is drawn around its words only (identical to text label 83); the grey pill button is about 2687,1730-2856,1776

**Minor (6)**

- `#8` input "Search" - **box**: search field box starts at x=715, after the magnifier, and is taller than the pill; the drawn field is the whole pill, about 608,17-2305,111
- `#14` input "Search datasets" - **box**: 'Search datasets' field box starts at x=714, after the magnifier; the drawn field starts at the pill's left edge, about x=608
- `#25` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at the banner top, about y=1706
- `#26` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706
- `#27` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706
- `#28` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706


## web_kaggle_03

Kaggle · 87 labels · Good overall; same cookie-banner issues as the other Kaggle pages (button boxed as text, cards extending under the banner).

**Major (1)**

- `#76` button "OK, Got it." - **box**: 'OK, Got it.' button box is drawn around its words only (identical to text label 86); the grey pill button is about 2687,1730-2856,1776

**Minor (6)**

- `#9` input "Search" - **box**: search field box starts at x=715, after the magnifier, and is taller than the pill; the drawn field is the whole pill, about 608,17-2305,111
- `#15` input "Search public notebooks" - **box**: 'Search public notebooks' field box starts at x=714, after the magnifier; the drawn field starts at the pill's left edge, about x=608
- `#28` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at the banner top, about y=1706
- `#29` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706
- `#30` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706
- `#31` link  - **box**: card link box runs to y=1800 underneath the cookie banner; the visible card ends at about y=1706


## web_rotten_tomatoes_01

Rotten Tomatoes · 70 labels · Good overall; header, carousel, dots and cookie banner are right. One duplicated-text link (25) and slightly tall social-icon boxes.

**Major (1)**

- `#25` link "Brought to you by" - **text**: Link carries text 'Brought to you by' that is already the tail of text label 40 ('Movies in Theaters Brought to you by'); the link should hold it as caption only. Its box also runs ~20px below the Fandango logo (to y=1232; content ends about 1212).

**Minor (6)**

- `#14` icon "Facebook" - **box**: Facebook icon glyph is only ~28px tall (y 412-440) but the box runs to y=453, ~13px loose at the bottom and past the grey bar edge.
- `#15` icon "X (formerly Twitter)" - **box**: X icon glyph is only ~28px tall (y 412-440) but the box runs to y=453, ~13px loose at the bottom and past the grey bar edge.
- `#16` icon "Instagram" - **box**: Instagram icon glyph is only ~28px tall (y 412-440) but the box runs to y=453, ~13px loose at the bottom and past the grey bar edge.
- `#17` icon "TikTok" - **box**: TikTok icon glyph is only ~28px tall (y 412-440) but the box runs to y=453, ~13px loose at the bottom and past the grey bar edge.
- `#18` icon "Youtube" - **box**: YouTube icon glyph is only ~28px tall (y 412-440) but the box runs to y=453, ~13px loose at the bottom and past the grey bar edge.
- `#19` icon "Bluesky" - **box**: Bluesky icon glyph is only ~28px tall (y 412-440) but the box runs to y=453, ~13px loose at the bottom and past the grey bar edge.

**Patterns**

- `clickable_image_not_interactable` (6): #64, #65, #66, #67, #68, #69
- `icon_as_button` (1): #0

**No label at all**

- 7th movie poster partially visible at the right edge of the row (about 2458,1312-2510,1530)

## osatlas_20240912_114242

LibreOffice · 139 labels · Boxes and captions are generally accurate; main gaps are the unlabeled New button, the '12' font size text, and systematic icon-as-button typing.

**Major (1)**

- `#61` input "Font Size" - **text**: Font Size field visibly shows '12' but text is empty and no text-line label covers it (the sibling fields 60/36 have text labels 136/137)

**Minor (5)**

- `#46` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id ':1.72/StatusNotifierItem', not a description of the blue shield tray icon
- `#99` menu "org.kde.StatusNotifierItem-14077-1" - **caption**: caption is a raw D-Bus id 'org.kde.StatusNotifierItem-14077-1', not a description of the blue 'g' tray icon
- `#121` icon "minimize window" - **box**: minimize box is 8x1 px around the dash glyph only, while close (123) covers the full 20x20 button; should be about 2464,35,2484,55
- `#122` icon "restore window" - **box**: restore box covers only the front square of the glyph (back square sticks out top-right) and not the button area
- `#124` button "Activities" - **box**: Activities button boxed around its glyphs only (12,8,74,19); the clickable top-bar button is roughly 0,0,86,27

**Patterns**

- `disabled_interactable` (6): #4, #6, #40, #74, #90, #101
- `gnome_status_group` (1): #19
- `icon_as_button` (64): #0, #2, #3, #4, #5, #6, #9, #10, #12, #14, #15, #17, #21, #22, #23, #26, #28, #30, #32, #33, #37, #38, #39, #40, #41, #42, #46, #48, #49, #50, #51, #52, #53, #54, #55, #62, #63, #64, #66, #67, #68, #69, #72, #74, #78, #79, #82, #83, #84, #86, #90, #92, #93, #94, #95, #97, #99, #101, #102, #103, #107, #108, #109, #112
- `sidebar_tab_as_checkbox` (5): #56, #76, #81, #89, #105

**No label at all**

- 'New' toolbar button (document icon + dropdown) at about 84,91,128,126, left of Open (55)
- top-bar clock button (only its text line 129 is labeled, non-interactable)
- scrollbar of the Gallery theme list at about 2500,241,2512,349 and scrollbar of the gallery thumbnail view at about 2500,391,2512,1400
- status-bar 'document modified / save' indicator icon at about 1887,1425,1899,1437 and the selection-mode icon left of it
- sidebar resize/hide handle at about 2244,755,2252,830

## osatlas_20240911_213645

LibreOffice · 133 labels · Mostly sound: menu rows full-width, toolbar boxes and captions correct; issues are systematic typing (icon-only buttons as button, sidebar tabs as checkbox) plus one text-only menu row box.

**Major (1)**

- `#97` menu "Clone Formatting" - **box**: Format-menu row 'Clone Formatting' is boxed around its words only (288,196,405,211); the clickable row is about 259,190,524,215 like its neighbours.

**Minor (4)**

- `#98` menu "Styles" - **box**: Menu-bar item 'Styles' box starts at y=70 while every other menu-bar item starts at y=64; top 6 px of the item cut off.
- `#99` menu "Help" - **box**: Menu-bar item 'Help' box starts at y=70 while the other menu-bar items start at y=64; top 6 px of the item cut off.
- `#110` icon "LibreOffice Writer" - **box**: Dock icon box (starts x=4) also takes in the orange running-indicator dot left of the Writer icon; other dock icons are boxed on the picture only.
- `#113` icon "Visual Studio Code" - **box**: Dock icon box (starts x=4) also takes in the orange running-indicator dot left of the VS Code icon.

**Patterns**

- `disabled_interactable` (8): #19, #31, #47, #51, #78, #79, #88, #100
- `gnome_status_group` (1): #120
- `gnome_topbar_text_not_interactable` (2): #14, #122
- `icon_as_button` (52): #0, #1, #3, #4, #7, #8, #10, #11, #13, #15, #17, #20, #21, #23, #24, #25, #27, #28, #30, #32, #34, #38, #39, #42, #45, #46, #48, #49, #51, #52, #53, #54, #56, #57, #59, #61, #62, #65, #66, #68, #70, #71, #74, #77, #80, #81, #82, #83, #87, #88, #93, #94
- `shortcut_not_in_text` (2): #84, #95
- `sidebar_tab_as_checkbox` (4): #16, #58, #63, #90

**No label at all**

- status bar selection-mode icon at about (1832,1431)
- status bar document-modified/save indicator icon at about (1868,1431)
- column headers A..AA and row headers 1..69 (only AB and AC have text labels)

## ariaui_260_c7760299

Firefox · 66 labels · Content labels are accurate; errors are the systematic toolbar typing (icon-only buttons, tabs), the grouped status icons and one help glyph typed image.

**Major (1)**

- `#19` image "Help icon" - **type**: 16px help '?' glyph typed image; it is an icon (the similar info glyph 44 is typed icon)

**Minor (3)**

- `#14` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#20` text "Mozilla Firefox (130.0.1)" - **box**: heading box runs to x=972 but the glyphs 'Mozilla Firefox (130.0.1)' end at about x=719
- `#39` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 31

**Patterns**

- `gnome_status_group` (1): #32
- `icon_as_button` (12): #0, #1, #2, #3, #4, #5, #6, #10, #11, #12, #13, #14
- `tab_as_link_or_button` (2): #33, #35

**No label at all**

- circular theme icon left of 'System theme — auto' (~343,450,376,483)
- hammer icons left of the two worker rows (~345,838,375,862 and ~345,910,375,934)
- gear icon in the 'Setup' row and Firefox icon in the 'This Firefox' row of the sidebar
- puzzle/hammer icons and collapse chevrons in the section headers (Temporary Extensions, Extensions, Service/Shared/Other Workers)

## osatlas_20240912_145425

LibreOffice · 140 labels · Boxes, text and captions are accurate; issues are almost all convention-level (icon-only controls typed button, sidebar tabs typed checkbox, greyed controls interactable). Dock is inconsistent: Firefox (118) is typed icon with a picture-only box while the other dock items are full-tile buttons.

**Major (1)**

- `#22` input "Font Size" - **text**: Font Size combo box visibly shows "10" but text is empty and no text label carries it (Font Name and Name Box each have a text label for their value)

**Minor (3)**

- `#3` menu ":1.21/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.21/StatusNotifierItem), not a description of the keyboard tray icon
- `#27` menu ":1.72/StatusNotifierItem" - **caption**: caption is a raw D-Bus id (:1.72/StatusNotifierItem), not a description of the blue shield tray icon
- `#114` menu "Help" - **box**: Help menu box (608,70,652,89) is shorter and tighter than its sibling menu-bar items (y 64-89); should be about 605,64,655,89

**Patterns**

- `disabled_interactable` (6): #15, #39, #49, #96, #98, #108
- `gnome_status_group` (1): #37
- `icon_as_button` (79): #0, #3, #5, #7, #8, #9, #10, #11, #12, #13, #15, #16, #17, #19, #21, #23, #24, #25, #26, #27, #28, #29, #32, #33, #34, #35, #36, #39, #40, #43, #44, #45, #46, #47, #48, #49, #50, #51, #53, #54, #56, #57, #58, #60, #61, #62, #63, #66, #67, #68, #69, #70, #71, #72, #73, #74, #77, #78, #79, #81, #82, #83, #84, #87, #88, #90, #92, #95, #96, #98, #99, #103, #104, #105, #106, #108, #109, #112, #113
- `sidebar_tab_as_checkbox` (5): #42, #52, #55, #86, #89

**No label at all**

- Help dock icon (about 0,438,72,505) between Ubuntu Software and Visual Studio Code
- status-bar zoom slider with its - and + buttons (about 2375-2500, 1420-1440)
- scrollbar of the open Currency dropdown list (about 1114-1124, 190-326)
- status-bar selection-mode and document-modified icons (about 1830-1880, 1420-1440)
- column headers A-W and row numbers 1-68 have no labels

## web_docker_hub_02

Docker Hub · 205 labels · Dense page labeled accurately: all 9 cards, stats icons, filter checkboxes and info icons are correctly boxed and read.

**Major (1)**

- `#30` button "Best match" - **type**: 'Best match' sort dropdown (select with chevron) typed button; a combo box should be type input, as the tag select (22) in web_docker_hub_01 is

**Minor (3)**

- `#0` link "Claim credits" - **text**: banner link carries text 'Claim credits' while text label 142 ('Get $250 in credits for Cloud Sandboxes. Claim credits') already holds those words; the link should carry it as caption
- `#187` text "Give" - **fragment**: 'Give' is half of the single rotated text line 'Give Feedback' on the side tab; should be one text label together with 188
- `#188` text "Feedback" - **fragment**: 'Feedback' is half of the single rotated text line 'Give Feedback' on the side tab; should be one text label together with 187

**Patterns**

- `logo_as_icon` (9): #65, #69, #74, #78, #82, #86, #90, #94, #97


## web_meetup_01

Meetup · 112 labels · Good overall; boxes and text are accurate. Only real error is the hidden world icon under the scroll arrow.

**Major (1)**

- `#32` icon "world icon" - **stray**: world icon of the 'Identity' tab is faded out and covered by the Scroll right button (13); nothing recognisable is drawn in the box

**Minor (3)**

- `#37` icon "icon" - **type**: 6px separator dot between organiser name and rating, labeled as an icon with caption 'icon'; decoration, not an icon
- `#43` icon "icon" - **type**: 6px separator dot between organiser name and rating, labeled as an icon with caption 'icon'; decoration, not an icon
- `#49` icon "icon" - **type**: 6px separator dot between organiser name and rating, labeled as an icon with caption 'icon'; decoration, not an icon

**Patterns**

- `avatar_as_icon` (10): #35, #39, #40, #41, #45, #46, #47, #51, #52, #53

**No label at all**

- the ten category tabs (All events, New Groups, Social Activities, ...) have no clickable label: only a non-interactable icon and a non-interactable text line each

## ariaui_250_396476b2

Firefox · 47 labels · Text labels are accurate; main problems are systematic typing (icon-only buttons and tabs typed button) and the grouped system-status menu.

**Major (1)**

- `#20` text "No passwords saved" - **box**: box spans the whole sidebar width (15-304) but the glyphs 'No passwords saved' only cover about x=91-228

**Minor (2)**

- `#14` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#32` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 24

**Patterns**

- `gnome_status_group` (1): #25
- `icon_as_button` (14): #0, #1, #2, #3, #4, #5, #6, #10, #11, #12, #13, #14, #16, #18
- `tab_as_link_or_button` (2): #26, #27

**No label at all**

- notification bell icon in the top bar right of the clock (~1014,5,1036,22)
- clock/date menu button: only a non-interactable text label 42 exists for the clickable clock
- Firefox favicons on the two tabs (~57,41,73,57 and ~280,41,296,57)

## osatlas_20240912_114101

LibreOffice · 132 labels · Toolbars and menu bar are accurate; the Styles sidebar list is boxed on words rather than rows (18 of 19 rows) and the Hierarchical combo is typed button; status-bar controls labeled in sibling screenshots are missing.

**Major (1)**

- `#102` button "Hierarchical" - **type**: 'Hierarchical' is a drop-down combo box (arrow at its right end), typed button; should be input.

**Minor (2)**

- `#104` menu "Addressee" - **box**: Style-list row 'Addressee' box is full width but only 22 px tall (2180,271,2514,293) and ends at the text baseline; the row is about 2180,272,2514,304.
- `#123` text "Sep 12  11:41" - **text**: Clock text has two spaces ('Sep 12  11:41'); the other screenshots of this session transcribe the same clock with one space.

**Patterns**

- `control_boxed_as_text` (18): #103, #105, #106, #107, #108, #109, #110, #111, #112, #113, #114, #115, #116, #117, #118, #119, #120, #121
- `disabled_interactable` (5): #35, #55, #58, #61, #84
- `gnome_status_group` (1): #100
- `gnome_topbar_text_not_interactable` (2): #40, #123
- `icon_as_button` (68): #1, #2, #3, #4, #7, #8, #9, #10, #11, #12, #15, #18, #19, #21, #22, #23, #24, #25, #26, #27, #28, #29, #30, #31, #32, #33, #35, #36, #37, #38, #39, #42, #43, #44, #45, #46, #48, #49, #50, #51, #52, #53, #54, #55, #56, #58, #60, #61, #63, #64, #65, #66, #68, #69, #70, #72, #73, #75, #76, #77, #79, #80, #81, #83, #84, #85, #86, #89
- `sidebar_tab_as_checkbox` (5): #5, #13, #17, #20, #87

**No label at all**

- status bar view-mode icons single-page / multi-page / book at about (2305..2359, 1431)
- status bar zoom slider with -/+ at about (2378,1426,2504,1436)
- status bar selection-mode icon at about (1862,1431) and document-modified icon at about (1892,1431)
- font size value '12' text inside the Font Size combo (the two neighbouring combos have text labels)

## web_shields_io_01

Shields.io · 43 labels · Good: nav links, headings, body lines and inline links all correct; only the badge/star widgets have their drawn words untranscribed.

**Major (1)**

- `#13` link  - **text**: GitHub star widget draws "Stars" and "27k" but the link has empty text and empty caption, and no text label covers those words; needs text (or text-line labels) for Stars / 27k

**Minor (2)**

- `#15` image  - **text**: badge image draws the words "build passing" but text is empty and no text label covers them
- `#16` image  - **text**: badge image draws the words "any text you like" but text is empty and no text label covers them


## osatlas_20240912_145821

LibreOffice · 245 labels · Accurate boxes and captions; one real type error (palette combo typed button) and one missing swatch. Dock is inconsistent: Firefox, Writer and Help (218, 219, 220) are typed icon with picture-only boxes while the other dock items are full-tile buttons.

**Major (1)**

- `#208` button "standard" - **type**: the "standard" palette selector in the Line Color popup is a drop-down list box (value plus arrow), typed button; should be input like the sidebar combo boxes

**Minor (1)**

- `#207` menu "Help" - **box**: Help menu box (553,70,600,89) is shorter than its sibling menu-bar items (y 64-89)

**Patterns**

- `color_swatch_as_menu` (120): #2, #3, #4, #8, #9, #12, #14, #18, #19, #21, #22, #23, #24, #26, #28, #31, #33, #34, #35, #37, #39, #40, #42, #43, #44, #45, #46, #48, #50, #51, #53, #55, #60, #61, #63, #64, #67, #68, #69, #70, #72, #74, #75, #79, #81, #86, #87, #92, #93, #94, #97, #98, #100, #102, #104, #106, #107, #108, #109, #110, #114, #117, #119, #120, #121, #123, #124, #125, #128, #129, #130, #132, #133, #134, #136, #138, #139, #140, #143, #144, #145, #146, #147, #148, #149, #150, #151, #154, #155, #156, #157, #159, #160, #162, #163, #165, #168, #169, #170, #171, #172, #173, #174, #178, #179, #180, #181, #182, #183, #184, #186, #188, #189, #193, #197, #198, #199, #200, #203, #204
- `disabled_interactable` (16): #29, #38, #49, #52, #58, #62, #66, #73, #82, #96, #101, #137, #158, #176, #187, #191
- `gnome_status_group` (1): #217
- `icon_as_button` (59): #0, #6, #7, #10, #11, #16, #25, #27, #29, #32, #36, #38, #49, #52, #56, #57, #58, #62, #66, #73, #76, #77, #82, #85, #89, #90, #91, #95, #96, #99, #101, #103, #111, #112, #113, #115, #116, #127, #135, #137, #141, #142, #153, #158, #161, #164, #166, #176, #177, #185, #187, #190, #191, #192, #194, #195, #201, #202, #206
- `sidebar_tab_as_checkbox` (5): #17, #78, #83, #118, #167

**No label at all**

- the selected swatch Dark Blue 1 in the palette grid (267,329,285,347, dotted selection frame) is the only one of 120 swatches with no label
- expander arrow of the sidebar Page section header (about 2163,165,2180,182)
- status-bar zoom slider with - and + buttons and the fit-page icon (about 2350-2500, 1420-1440)
- Pages-pane collapse handle (grey bar with arrow, about 314,736,322,810)
- Activities button has only a text label, no control label

## web_adminlte_03

AdminLTE · 141 labels · Clean: calendar day numbers, headers, view buttons, colour swatches and form all fit. Only the avatar type and a meaningless checkbox caption.

**Major (1)**

- `#43` icon "User Image" - **type**: round user avatar photo typed icon; it is a picture, should be image

**Minor (1)**

- `#28` checkbox "on" - **caption**: caption 'on' is the checkbox's DOM value, not a description; the checkbox is 'remove after drop'

**Patterns**

- `disabled_interactable` (1): #38
- `icon_as_button` (2): #4, #5
- `nav_row_as_link` (15): #12, #13, #14, #15, #16, #17, #18, #19, #20, #21, #22, #23, #24, #25, #26

**No label at all**

- the five draggable event chips (Lunch, Go home, Do homework, Work on UI design, Sleep tight; each about 571-1048 wide, 68 px high) have only their text labeled, not the chip
- calendar event bars 'All Day Event' (about 1124,588-1362,635) and 'Long Event' (about 1372,1134-2102,1182) have only their text labeled
- AdminLTE logo picture in the brand bar (about 42,20-108,88)
- sidebar row icons and expand chevrons - none labeled

## web_apple_02

Apple · 54 labels · Clean and accurate apart from one image label on blank space; heading text boxes ('Shop', 'iPhone') are line-height tall and overlap slightly.

**Major (1)**

- `#29` image  - **stray**: image box is a 21 px sliver (2859,1364,2880,1800) at the right screen edge where only blank white card background is visible; nothing of the fourth product picture is drawn there

**Minor (1)**

- `#15` link "Shop" - **text**: the word 'Shop' is already the end of text label 35 ('...eligible product. Shop'); the link should carry it as caption, not text (or 35 should stop before it)

**Patterns**

- `icon_as_button` (2): #0, #13

**No label at all**

- clipped heading of the fourth product card at the right edge ('iP', about 2857,1258-2880,1308)

## web_cloudflare_02

Cloudflare · 93 labels · Good overall; one toggle segment boxed as text, product tabs typed button.

**Major (1)**

- `#89` button "CF" - **box**: 'CF' segment of the CLI toggle is boxed around its two letters only (30x18px); should cover the whole segment like its sibling 30 'Wrangler', about 2668,937-2730,981

**Minor (1)**

- `#27` button "Monetize" - **other**: 'Monetize' sidebar row is cut off by the bottom screen edge: only its top 22px border sliver is on screen and the name is not readable

**Patterns**

- `tab_as_link_or_button` (4): #31, #32, #33, #34

**No label at all**

- '/' shortcut key hint inside the Filter sidebar input at ~510,168-550,208 (labeled as text in web_cloudflare_01, not here)
- orange Cloudflare cloud logo mark at ~48,36-140,76 (image 42 covers only the CLOUDFLARE wordmark)

## web_adminlte_04

AdminLTE · 101 labels · Clean: all form inputs, labels, buttons and headings fit and the texts match. Only the avatar type.

**Major (1)**

- `#46` icon "User Image" - **type**: round user avatar photo typed icon; it is a picture, should be image

**Patterns**

- `disabled_interactable` (2): #42, #44
- `icon_as_button` (2): #4, #5
- `nav_row_as_link` (16): #12, #13, #14, #15, #16, #17, #18, #19, #20, #21, #22, #23, #24, #25, #26, #27

**No label at all**

- text input under 'Flat .rounded-0', cut by the bottom screen edge (about 571,1765-1635,1800, placeholder tops visible)
- AdminLTE logo picture in the brand bar (about 42,20-108,88)
- sidebar row icons and expand chevrons - none labeled

## web_adminlte_05

AdminLTE · 141 labels · Clean: every table cell, header, sort icon and pagination control fits and the texts match. Only the avatar type.

**Major (1)**

- `#37` icon "User Image" - **type**: round user avatar photo typed icon; it is a picture, should be image

**Patterns**

- `disabled_interactable` (1): #29
- `icon_as_button` (2): #4, #5
- `nav_row_as_link` (16): #12, #13, #14, #15, #16, #17, #18, #19, #20, #21, #22, #23, #24, #25, #26, #27

**No label at all**

- card heading 'DataTable with default features' cut by the bottom screen edge (about 571,1790-1030,1800, top of the glyphs visible)
- AdminLTE logo picture in the brand bar (about 42,20-108,88)
- sidebar row icons and expand chevrons - none labeled

## web_airbnb_01

Airbnb · 120 labels · Clean: destination cells, footer links, header images and texts all fit. Only the Where field box and the tab-type convention.

**Major (1)**

- `#6` input "Search destinations" - **box**: the 'Where' search field is boxed around its placeholder line only (654,270,1083,306); its clickable segment of the search pill spans about 592,204-1150,336, the way the neighbouring 'When' (7) and 'Who' (8) segments are boxed

**Patterns**

- `tab_as_link_or_button` (13): #1, #2, #3, #4, #5, #13, #14, #15, #16, #17, #18, #19, #20


## web_can_i_use_01

Can I Use · 143 labels · Clean: boxes, text and line splits all check out; only the usage select is mistyped and the bottom tabs are typed button.

**Major (1)**

- `#14` button "all users" - **type**: native select dropdown ('all users' with up/down arrows) typed button; a combo box should be type input

**Patterns**

- `tab_as_link_or_button` (5): #22, #23, #24, #25, #26


## web_hugging_face_02

Hugging Face · 130 labels · Clean; paragraph lines, inline links, chips and sidebar widgets all fit. Only the search field type plus convention-level points.

**Major (1)**

- `#1` button  - **type**: the header search field (magnifier, placeholder 'Search models, datasets, users...', ⌘K hint) is a text field; should be input, not button

**Patterns**

- `emoji_not_in_text` (8): #59, #100, #101, #102, #103, #119, #120, #121
- `icon_as_button` (2): #8, #28
- `tab_as_link_or_button` (3): #25, #26, #27


## web_mailchimp_01

Mailchimp · 43 labels · Clean: modal texts, checkboxes, buttons and cookie bar all fit; the dimmed page header behind the modal is (reasonably) unlabeled.

**Major (1)**

- `#1` button "Select" - **type**: the 'What's your industry?' control is a select / combo box (placeholder 'Select' plus drop-down arrow); should be input, not button


## web_pandora_01

Pandora · 38 labels · Accurate; cookie dialog, search field and plan cards are boxed and transcribed correctly.

**Major (1)**

- `#13` icon  - **interactable**: the round '?' help icon at the end of the top nav (next to View Plans / Sign Up / Log In) is marked interactable=no; it is the Help button, so it should be yes (caption 'Help')


## web_rust_docs_02

Rust Docs · 88 labels · Sidebar chapter links, body text lines and inline links all fit and read correctly; only the resize handle's interactable flag is wrong.

**Major (1)**

- `#39` icon  - **interactable**: This dotted grip is the sidebar resize (drag) handle; it is marked interactable=no and has no caption - should be interactable (caption e.g. 'resize sidebar').

**Patterns**

- `icon_hit_area_box` (4): #29, #30, #31, #32


## web_wolfram_alpha_01

Wolfram Alpha · 33 labels · Clean and complete; one tagline rendered as a picture is typed image instead of text.

**Major (1)**

- `#13` image  - **type**: this is a drawn line of text, 'FROM THE MAKERS OF WOLFRAM LANGUAGE AND MATHEMATICA', typed image with empty text; should be text with those words (or at least carry them)


## web_steam_store_01

Steam Store · 47 labels · Good: menus, search, banner text, featured capsule and thumbnails are all correct; only cosmetic box padding on the top nav links.

**Minor (6)**

- `#0` link "STORE" - **box**: STORE link box runs from the top of the page (y 0-145) with about 85px of empty header above the word (word at y 86-126); invisible hit-area padding
- `#1` link "COMMUNITY" - **box**: COMMUNITY link box runs from y=0 to 145 with about 85px of empty header above the word (word at y 86-126)
- `#2` link "ABOUT" - **box**: ABOUT link box runs from y=0 to 136 with about 85px of empty header above the word (word at y 86-126)
- `#3` link "SUPPORT" - **box**: SUPPORT link box runs from y=0 to 136 with about 85px of empty header above the word (word at y 86-126)
- `#39` icon "Steam logo, home" - **text**: logo draws the wordmark "STEAM" inside the box but text is empty and no text label covers it
- `#40` icon "search" - **box**: search button box starts at x=2596 but the blue button starts at x=2578 (flush with the input); left 18px of the button is outside the box


## web_arxiv_02

arXiv · 99 labels · Clean overall; text lines, tabs, toggles and links all correct, only a few loose link boxes.

**Minor (5)**

- `#0` link  - **text**: arXiv logo link has neither text nor caption although the wordmark 'arXiv' is drawn; add caption/text 'arXiv'
- `#16` link "view license" - **box**: 'view license' link box runs to x=2848, about 170px of empty space past the end of the words (2677); should end at the text
- `#24` link "cs.AI" - **box**: cs.AI link box starts at x=2396 but the link text starts at 2434: 38px of empty indent included on the left
- `#25` link "cs.CL" - **box**: cs.CL link box includes 38px of empty indent on the left (text starts at 2434)
- `#26` link "cs.LG" - **box**: cs.LG link box includes 38px of empty indent on the left (text starts at 2434)

**No label at all**

- magnifier icon inside the Search header link (about 2240,35,2275,68) has no icon label

## web_substack_01

Substack · 105 labels · Good quality. The third-row post card that holds image 35 has no card link label unlike its siblings 15-20 (not certain it is clickable).

**Minor (5)**

- `#13` link "Health Politics" - **box**: chip link box runs to x=2624 underneath the arrow button 14 (2560-2624); the visible part of the chip ends at about x=2560
- `#47` text "and Joe Rogan viewers, and" - **text**: line is drawn 'and Joe Rogan viewers, and...' - the truncation ellipsis is drawn but left out of both box and text
- `#63` text "choosing the wrong thing, over" - **text**: line is drawn 'choosing the wrong thing, over...' - the truncation ellipsis is drawn but left out of both box and text
- `#82` text "Christmas cookies? Holiday" - **text**: line is drawn 'Christmas cookies? Holiday...' - the truncation ellipsis is drawn but left out of both box and text
- `#87` text "Health" - **text**: text says 'Health' but only a faded 'Healt' is visible; the final h is hidden under the 'More categories' arrow button and the box runs onto that button

**Patterns**

- `avatar_as_icon` (11): #21, #22, #23, #24, #25, #26, #29, #32, #36, #37, #38


## web_usps_02

USPS · 84 labels · Clean; only ™ superscript handling (one split into its own label, four with stray spaces).

**Minor (5)**

- `#57` text "Enter city and state to see all the ZIP Codes ™ for" - **text**: drawn '...all the ZIP Codes™ for'; text has an extra space before ™
- `#65` text "Enter a ZIP Code ™ to see the cities it covers." - **text**: drawn 'Enter a ZIP Code™ to see the cities it covers.'; text has an extra space before ™
- `#51` text "city, and state to see a specific ZIP Code ™ ." - **text**: drawn '...a specific ZIP Code™.'; text has extra spaces around ™ ('Code ™ .')
- `#55` text "™" - **fragment**: the superscript ™ of the heading 'Look Up a ZIP Code™' is labeled on its own; it belongs with text 49
- `#83` text "Cities by ZIP Code ™" - **text**: drawn 'Cities by ZIP Code™'; text has an extra space before ™


## ariaui_270_c6a29c7a

Firefox · 46 labels · Context menu and tiles are labelled correctly (covered Wikipedia/Reddit tiles rightly omitted); two shifted boxes plus the systematic icon-only-button/tab typing and grouped status icons.

**Minor (4)**

- `#12` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#32` input "Search with Google or enter address" - **box**: input box starts at y=563 but the white search field starts at y~546 (field is about 600,546,1320,598); top third of the field is outside the box
- `#33` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 26
- `#45` text "Import bookmarks..." - **box**: text box is shifted ~15px left (14,119,157,134): it covers the import icon and cuts off the trailing ellipsis; glyphs span about 33-169

**Patterns**

- `gnome_status_group` (1): #27
- `icon_as_button` (14): #0, #1, #2, #3, #4, #5, #6, #7, #9, #10, #11, #12, #15, #18
- `tab_as_link_or_button` (1): #28

**No label at all**

- Firefox favicon on the New Tab tab (~55,41,71,57)

## osatlas_20240912_113734

LibreOffice · 129 labels · Format menu rows are full-width and texts correct; the Text submenu is half full-row boxes and half text-only boxes; type conventions are mixed (icon vs button for the same kind of toolbar/dock control).

**Minor (4)**

- `#22` menu ":1.72/StatusNotifierItem" - **caption**: Caption ':1.72/StatusNotifierItem' is a raw bus identifier, not a description of the blue shield 'A' tray icon.
- `#58` menu "org.kde.StatusNotifierItem-14077-1" - **caption**: Caption 'org.kde.StatusNotifierItem-14077-1' is a raw identifier, not a description of the keyboard/input-source tray icon.
- `#105` menu "Clone Formatting" - **box**: Format-menu row 'Clone Formatting' box starts at x=288 (skips the icon gutter); the row starts at x=259 like its neighbours.
- `#110` icon "Firefox web browser" - **box**: Dock icon box (starts x=4) also takes in the orange running-indicator dot left of the Firefox icon.

**Patterns**

- `control_boxed_as_text` (11): #94, #95, #96, #97, #98, #99, #100, #101, #102, #103, #104
- `disabled_interactable` (4): #2, #5, #62, #71
- `gnome_status_group` (1): #65
- `gnome_topbar_text_not_interactable` (1): #121
- `icon_as_button` (38): #3, #4, #5, #9, #11, #12, #13, #17, #19, #22, #24, #27, #28, #33, #34, #35, #36, #39, #40, #49, #50, #51, #54, #56, #58, #59, #61, #63, #72, #73, #76, #77, #79, #82, #84, #85, #87, #93
- `shortcut_not_in_text` (9): #15, #16, #41, #81, #94, #95, #97, #100, #101
- `sidebar_tab_as_checkbox` (5): #8, #18, #38, #89, #92

**No label at all**

- status bar selection-mode icon at about (1862,1431) and document-modified icon at about (1892,1431)

## web_netlify_01

Netlify · 85 labels · Accurate overall; text exact, nav and banner links correct. Only box-extent conventions and one clipped line at the bottom edge.

**Minor (4)**

- `#20` button "Equip agent" - **type**: 'Equip agent' is the selected tab of a two-tab panel, typed button; a tab is menu by the type list
- `#21` button "Learn" - **type**: 'Learn' is the second tab of the two-tab panel, typed button; a tab is menu by the type list
- `#77` icon "code" - **box**: code icon boxed as the 18x12 '<>' glyph only, while sibling card icons 75/76 are boxed as the whole 40px rounded tile (here about 1192,475-1232,515); make consistent
- `#84` text "Nov 18, 2026" - **fragment**: date line is clipped by the bottom edge of the screenshot: only the top 6px of the glyphs are visible (the comma is not drawn at all), yet text is the full 'Nov 18, 2026'

**Patterns**

- `link_box_full_row` (5): #17, #18, #19, #27, #28


## ariaui_267_bc283581

Firefox · 44 labels · Clean screenshot; boxes and texts are right, flags are almost all the systematic icon-only-button/tab typing plus the grouped status icons.

**Minor (3)**

- `#12` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#16` button "Search with Google or enter address" - **type**: the new-tab search box is drawn as a text field (G logo + placeholder) but typed button; visually it is an input
- `#29` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 23

**Patterns**

- `gnome_status_group` (1): #24
- `icon_as_button` (15): #0, #1, #2, #3, #4, #5, #6, #7, #9, #10, #11, #12, #15, #25, #26
- `tab_as_link_or_button` (1): #27

**No label at all**

- notification bell icon in the top bar right of the clock (~1010,5,1032,22)
- Google 'G' logo inside the new-tab search box (~619,560,640,582)
- clock/date menu button: only a non-interactable text label 31 exists for the clickable clock

## ariaui_397_57d06e34

Firefox · 56 labels · Responsive Design Mode toolbar and the open throttling menu are labelled correctly and completely; flags are the systematic icon-only-button/tab typing, grouped status icons and one partly covered search box.

**Minor (3)**

- `#22` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#36` button "Search with Google or enter address" - **other**: miniature search box is partly covered by the open throttling menu (menu ends at y~433 over x=912-1064, so only the left 44px and the bottom half are visible), and the placeholder in text/caption is mostly hidden; it is also drawn as a text field but typed button
- `#50` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 43

**Patterns**

- `gnome_status_group` (1): #44
- `icon_as_button` (17): #10, #11, #12, #13, #14, #15, #16, #17, #19, #20, #21, #22, #28, #32, #33, #34, #35
- `tab_as_link_or_button` (1): #46

**No label at all**

- viewport resize grip at the bottom-right corner of the simulated viewport (~1113,673,1127,687)

## web_costco_01

Costco · 98 labels · Good quality; only small box insets on three inputs and one link-styled control typed button; banner artwork text is partly unlabeled.

**Minor (3)**

- `#11` input "Search Costco" - **box**: search input box stops at x=1142 but the drawn field continues to the search icon at x=1187 (about 45px short on the right)
- `#36` input  - **box**: Email Address input box is inset ~12px from the drawn rounded field border on the left and right (border spans about 1448-1740)
- `#37` input  - **box**: Membership Number input box is inset ~12px from the drawn rounded field border on the left and right (border spans about 1448-1740)

**Patterns**

- `button_styled_link` (1): #38

**No label at all**

- price text '$999.99' in the LG banner pill at ~505,535-705,590 (the 'Starting at' line above it is labeled, the price is not)
- Black Friday Savings banner picture at 260,685-1660,1043 has no image label (the LG banner has image 45)
- LG logo in the banner at ~327,405-427,450

## web_excalidraw_libraries_01

Excalidraw Libraries · 34 labels · Clean: headings, text lines, inline links (caption-only), search field, library images and the two action links are all correct; only three sort links are a separator dot too wide.

**Minor (3)**

- `#27` link "Updated" - **box**: 'Updated' sort link box starts at x=1053 and takes in the grey separator dot before the word (word starts at about 1068)
- `#29` link "Downloads This Week" - **box**: 'Downloads This Week' sort link box starts at x=1468 and takes in the separator dot before the words (words start at about 1484)
- `#30` link "Author" - **box**: 'Author' sort link box runs to x=1941 and takes in the separator dot after the word (word ends at about 1925)


## web_flickr_01

Flickr · 38 labels · Clean: nav tabs typed menu, photos typed image with captions, consent banner text and links all right; only small box issues.

**Minor (3)**

- `#4` link  - **text**: flickr logo link has neither text nor caption although the wordmark 'flickr' is drawn; add caption 'flickr'
- `#6` input "Photos, people, or groups" - **box**: search input box (819-2281 x 272-312) covers only the inner text area, about half of the drawn search pill, which runs from about x=730 to 2312 and y=252 to 332
- `#35` image "photo: black and white country path with fence" - **box**: photo box starts at x=298 but the picture starts at x=288 (its dark left edge is photo content, same left margin as photo 32); 10px of the image left out

**No label at all**

- share-arrow icon inside the Share button (about 2310,520,2360,558) has no icon label
- '|' separator between Privacy Policy and Cookie Policy (about 280,1622,290,1652) has no text label

## web_ghost_01

Ghost · 45 labels · Clean: nav, CTA and all text/icons inside the embedded dashboard mock-up (correctly non-interactable) are right; only the two giant headline lines use loose, overlapping line boxes.

**Minor (3)**

- `#0` link  - **text**: ghost logo link has neither text nor caption although the wordmark 'ghost' is drawn; add caption 'ghost'
- `#10` text "Turn your audience" - **box**: headline line 'Turn your audience' is boxed as its CSS line box (y 557-789): about 45px of empty space above the glyphs (which start near y=603), and it overlaps the box of line 12 by 40px
- `#12` text "into a business." - **box**: headline line 'into a business.' is boxed as its CSS line box (y 749-981): starts 45px above the glyphs, inside line 10's descenders, and ends about 44px below the baseline (about y=937)

**No label at all**

- green up-arrow icons before '+4%', '+1%', '+8%' in the dashboard mock-up (about 893,1362,910,1378; 1562,1362,1578,1378; 2244,1362,2260,1378)
- chevrons of the Product and Resources nav buttons (inside the button boxes) have no icon labels

## web_gumroad_01

Gumroad · 64 labels · Controls and text lines are right (category links, sort tabs typed menu, clipped carousel text transcribed as visible); main gap is that none of the product cover images is labeled.

**Minor (3)**

- `#1` input "Search products" - **box**: search input box starts at x=708, cutting through the magnifier; the drawn field outline starts at about x=650 (box should be about 650-2286)
- `#17` link "Patronage Program" - **box**: 'Patronage Program' title link box runs to x=1486 (card padding edge) while the title ends at 1288; about 200px of empty space on the right
- `#18` link "Imperium Press" - **box**: 'Imperium Press' creator link box runs to x=1486 while the avatar + name end at about 1219; nearly half of the box is empty

**No label at all**

- cover image of the first featured product, the statue picture (about 130,648,885,1404), has no image label
- cover image of the second featured product (about 1586,648,2340,1404) has no image label
- product thumbnails of the 'On the market' row at the bottom (about 880,1655,1482,1800; 1515,1655,2117,1800; 2150,1655,2752,1800) have no image labels
- chevron of the 'More' category link (about 2498,222,2524,244)

## web_python_docs_01

Python Docs · 82 labels · Good overall; only the sidebar collapse control is mislabeled, plus DOM-join spaces before punctuation in three text lines.

**Minor (3)**

- `#75` text "systems. Path classes are divided between pure paths , which provide purely computational operations without" - **text**: Text has a stray space before the comma: 'pure paths , which' is drawn 'pure paths, which'.
- `#76` text "I/O, and concrete paths , which inherit from pure paths but also provide I/O operations." - **text**: Text has a stray space before the comma: 'concrete paths , which' is drawn 'concrete paths, which'.
- `#79` text "WindowsPath when running on Unix, but you can instantiate PureWindowsPath ." - **text**: Text has a stray space before the final period: 'PureWindowsPath .' is drawn 'PureWindowsPath.'.

**Patterns**

- `disabled_interactable` (1): #57
- `select_as_button` (3): #5, #6, #12


## web_stackblitz_01

StackBlitz · 20 labels · Clean: every label is on the right element with the right type and text; only the three hero headline lines use loose, overlapping line boxes.

**Minor (3)**

- `#6` text "How product &" - **box**: headline line box is the CSS line box: about 28px of empty space above the glyphs (glyphs start near y=174) and it overlaps label 11 by 4px
- `#7` text "work together with AI" - **box**: headline line box starts about 28px above the glyphs (glyphs start near y=415), inside line 2's descender zone
- `#11` text "engineering teams" - **box**: headline line box is about 25px loose above the glyphs and overlaps label 7 by 12px (y 386-398)


## web_stripe_docs_03

Stripe Docs · 115 labels · Clean; text exact, types right. Only loose/inconsistent link boxes.

**Minor (3)**

- `#0` link  - **box**: logo link box (8,0)-(330,131) is far looser than the 'stripe DOCS' logo it wraps (48,37)-(290,87) and runs past the header top
- `#43` link "Build a subscriptions integration, and set up pricing models" - **box**: link box runs to x=1744, about 170px past the end of the link (text ends 1533, arrow icon ends 1573)
- `#107` link "Overview" - **box**: current-page sidebar link 'Overview' boxed around its words only (x from 57), while every sibling sidebar link is boxed from the row's left edge x=24


## web_zapier_01

Zapier · 84 labels · Clean: tiles, rows and nav boxed as full controls, text exact. Only cosmetic issues at truncated/faded text.

**Minor (3)**

- `#38` text "plan governance" - **text**: chip reads '(Enterp)rise plan governance' with 'rise' still faintly visible at x~160-222 in the carousel fade; label covers only 'plan governance'
- `#59` text "with Google Sheets, and get automated insights from..." - **box**: text ends with '...' but the box stops at x=1673 before the drawn ellipsis (which ends ~1697)
- `#74` text "track of all your emails with threaded conversations,..." - **box**: text ends with '...' but the box stops at x=2607 before the drawn ellipsis (which ends ~2632)


## ariaui_266_c0876355

Ubuntu desktop · 20 labels · Sparse desktop; every element is labelled and captions are right, only the systematic issues remain (dock launchers are icon-only buttons typed button, grouped status icons, words-only boxes on top-bar buttons).

**Minor (2)**

- `#17` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27
- `#18` button "Nov 4 04:42" - **box**: clock button boxed around the date/time words only (921,8,1000,18); the clickable clock button also contains the bell 19 and spans the bar height (~911,0,1041,27)

**Patterns**

- `gnome_status_group` (1): #1
- `icon_as_button` (14): #2, #3, #4, #5, #6, #7, #8, #9, #10, #11, #12, #13, #14, #15


## ariaui_378_d0fda760

Firefox · 54 labels · All table texts and numbers are exact and tightly boxed; only the systematic toolbar issues remain (icon-only buttons and tab typed button, grouped status icons).

**Minor (2)**

- `#15` button "Firefox" - **caption**: caption 'Firefox' on the hamburger button; it is the application menu ('Open application menu')
- `#22` button "Activities" - **box**: Activities button boxed around its words only (18,8,80,19); the clickable top-bar button spans about 0,0,99,27 like neighbour 16

**Patterns**

- `gnome_status_group` (1): #17
- `icon_as_button` (13): #0, #1, #2, #3, #4, #5, #6, #7, #11, #12, #13, #14, #15
- `tab_as_link_or_button` (1): #18

**No label at all**

- process-type icons at the left of the table rows (Firefox logo ~11,149,27,165 and ~11,179,27,194; puzzle piece ~11,239,27,255; link icons on Utility/Network/Preallocated rows)
- gauge favicon on the Process Manager tab (~55,41,71,57)

## web_arxiv_01

arXiv · 113 labels · Clean: every link has a text line over it with caption-only links, boxes fit; only edge cases flagged.

**Minor (2)**

- `#0` link  - **text**: arXiv logo link has neither text nor caption although the wordmark 'arXiv' is drawn; add caption/text 'arXiv'
- `#96` text "DynMF2: Rigid Motion Factorization by Expectation-Maximization for Monocular 4D Reconstruction and Motion Segmentation" - **other**: title line is cut off by the bottom edge of the screenshot (only the top half of the glyphs is drawn), yet text gives the full sentence; keep only if half-clipped lines are meant to be labeled

**No label at all**

- magnifier icon inside the Search header link (about 2240,35,2275,68) has no icon label

## web_cloudflare_01

Cloudflare · 134 labels · Very clean; only two controls duplicate their inner text line and the cloud logo mark has no image label.

**Minor (2)**

- `#10` button "Copy as Markdown" - **text**: button carries text 'Copy as Markdown' while text label 102 inside it already has those words; the button should hold it as caption (as link 12 'Agent setup' does)
- `#11` link "View as Markdown" - **text**: link carries text 'View as Markdown' while text label 103 inside it already has those words; should be caption, not text

**No label at all**

- orange Cloudflare cloud logo mark at ~48,36-140,76 (image 62 covers only the CLOUDFLARE wordmark)

## web_dribbble_01

Dribbble · 109 labels · Clean: all 109 labels sit on the right element with right text. Convention notes only: the 12 shot thumbnails are typed link (no image label), and the 8 round user avatars are typed icon, non-interactable.

**Minor (2)**

- `#0` link  - **text**: Dribbble logo link has neither text nor caption although the wordmark 'Dribbble' is drawn; add caption 'Dribbble'
- `#77` text "Ronas IT | UI/UX ..." - **box**: text says 'Ronas IT | UI/UX ...' but the box ends at x=1059, before the drawn truncation ellipsis (about 1066-1083); extend the box or drop the ellipsis from text

**No label at all**

- chevrons of the Shots / Category / Tags / Color / Timeframe / Popular dropdowns and of the four nav links have no icon labels (all sit inside their control's box)

## web_microsoft_01

Microsoft · 94 labels · Clean page; text and boxes accurate apart from two slightly short text boxes and the full-row card link boxes.

**Minor (2)**

- `#86` text "Build and deploy connected applications, networks, and web" - **box**: box ends at x=399 in the middle of the last word 'web'; the line's glyphs run to about x=413
- `#89` text "provisioned, easily managed, and seamlessly connected to an" - **box**: box ends at x=874 before the last word 'an'; the line's glyphs run to about x=893

**Patterns**

- `icon_as_image` (8): #70, #71, #72, #73, #74, #75, #76, #77
- `link_box_full_row` (8): #17, #18, #19, #20, #21, #22, #23, #24


## web_mui_dashboard_03

MUI Dashboard · 38 labels · Clean sign-in form; same inner-area input boxes as web_mui_dashboard_02 (pattern input_boxed_as_inner_text_area), everything else correct.

**Minor (2)**

- `#5` input "your@email.com" - **box**: email field boxed as the inner input area (781,414-1139,434); the drawn (focused) field frame is about 768,404-1152,444
- `#6` input "••••••" - **box**: password field boxed as the inner input area (781,498-1139,518); the drawn field frame is about 768,488-1152,528


## web_shopify_01

Shopify · 21 labels · Clean; only the two hero headline lines have loose, mutually overlapping line boxes. Theme preview cards (7-9) are single clickable links, which is right.

**Minor (2)**

- `#11` text "Choose the right theme" - **box**: headline line box is the CSS line box: about 29px of empty space above the glyphs and it overlaps label 12's box by 25px; tighten to the glyphs (roughly y 380-530)
- `#12` text "for your business" - **box**: headline line box starts about 29px above the glyphs, inside line 1's descender zone and overlapping label 11; tighten to the glyphs (roughly y 538-682)


## web_stripe_docs_01

Stripe Docs · 113 labels · Very clean: sidebar links, nav, toolbar buttons and body lines all correct. Card links 45/46 are boxed around the card's inner content (694-1298) rather than the visible card outline (656-1336); fine if only the inner block is the anchor.

**Minor (2)**

- `#0` link  - **box**: logo link box (8,0-330,131) is much larger than the logo it wraps (48,37-290,87): about 40px of empty padding on every side, reaching the top edge of the page
- `#47` image  - **text**: logo image is the wordmark "stripe DOCS" but text and caption are empty, and no text label covers it

**Patterns**

- `tab_as_link_or_button` (5): #40, #41, #42, #43, #44


## web_yahoo_finance_01

Yahoo Finance · 163 labels · Accurate and nearly complete; news photos are covered only by their link labels (34, 39, 41, 43), no separate image labels.

**Minor (2)**

- `#1` input "Search for news, tickers or companies" - **box**: search input box runs to x=1324 and so contains the green search button 2 (1180-1324); the field itself ends at x=1180
- `#62` icon  - **type**: this is the Gold sparkline chart clipped to a 13px sliver by the carousel edge, typed icon; its six sibling sparklines (56-61) are image

**Patterns**

- `icon_as_button` (1): #2

**No label at all**

- small text 'Santander Bank, N.A. Member FDIC' under the Openbank logo (about 503,754-702,768) has no text label
- five-star rating graphic under it (about 503,772-622,796) has no label
- Bankrate logo after 'Powered by' (about 2212,522-2368,554) has no image label

## web_asana_01

Asana · 40 labels · Clean: all 40 labels are on the right element with right type and text; only the decorative hero images/icons are unlabeled.

**Minor (1)**

- `#0` link  - **text**: asana logo link has neither text nor caption although the wordmark 'asana' is drawn; add caption/text 'asana'

**Patterns**

- `button_styled_link` (2): #6, #7

**No label at all**

- Google 'G' logo inside the Google button (about 1075,1220,1135,1285)
- Microsoft logo inside the Microsoft button (about 1605,1220,1665,1285)
- avatar photo in the top pill (about 1125,225,1220,318) and the mascot images next to it
- blue document icon in the Enablement card (about 80,1352,165,1425)
- green check icon in the 'Product launched!' card (about 2305,1435,2375,1505)

## web_bootstrap_examples_03

Bootstrap Examples · 104 labels · Labels are correct throughout (links, collapse buttons, list rows, text lines); one occluded text and the theme toggle type inconsistency.

**Minor (1)**

- `#95` text "Mon" - **text**: 'Mon' is partly covered by the floating theme-toggle button (the 'n' is cut at x=2740, reads 'Mor'); box runs 4px under the button

**Patterns**

- `icon_as_button` (1): #0

**No label at all**

- row icons (house, speedometer, table, grid, person) at x 60-100 inside sidebar links 2-6 and at x 668-708 inside links 9-13 have no icon labels
- avatar photos inside the 'mdo' dropdown links 7 (32,1704,96,1768), 14 (640,1704,704,1768) and 16 (1252,1720,1300,1768) have no image labels
- chevron icons inside collapse buttons 18, 22, 23, 24 (about x 1456-1490)

## web_bootstrap_examples_06

Bootstrap Examples · 25 labels · Clean: headings, display text lines, toc buttons and header are right; one loose link box.

**Minor (1)**

- `#5` link "Documentation" - **box**: Documentation link box runs to x=484, about 200px of empty space past the underlined word (ends 286); tighten to icon + word unless the full row is meant as the clickable shape

**No label at all**

- small code/doc icon at the left of the Documentation link (about 26,506,52,534)
- chevron icons inside collapse buttons 2, 3, 4 (about x 2455-2475)

## web_desmos_01

Desmos · 57 labels · Accurate: all toolbar icons, axis numbers and toast text are correctly boxed; only convention-level issues.

**Minor (1)**

- `#24` image "powered by desmos" - **box**: 'powered by desmos' image box runs down to the screen edge (y=1800) but the logo art ends at about y=1760; ~40px of blank space below

**Patterns**

- `button_styled_link` (2): #17, #18
- `disabled_interactable` (3): #1, #10, #11
- `icon_as_button` (1): #22


## web_docker_hub_01

Docker Hub · 88 labels · Accurate throughout; inline links, icons and the tag summary panel are all correctly boxed.

**Minor (1)**

- `#0` link "Claim credits" - **text**: banner link carries text 'Claim credits' while text label 62 ('Get $250 in credits for Cloud Sandboxes. Claim credits') already holds those words; the link should carry it as caption

**Patterns**

- `tab_as_link_or_button` (2): #12, #13


## web_engadget_01

Engadget · 75 labels · Clean: nav links, social icons, category badges, article image links, headline lines and bylines are all boxed and transcribed correctly.

**Minor (1)**

- `#0` link  - **text**: engadget logo link has neither text nor caption although the wordmark 'engadget' is drawn; add caption 'engadget'

**No label at all**

- envelope icon inside the Newsletter pill (about 2448,52,2478,78)
- small dropdown carets right of News / Reviews / Buying Guides / Gaming nav links (inside the link boxes) have no icon labels

## web_glitch_01

Glitch · 32 labels · Clean: nav links, card links, card images, dates and headline lines are all correct.

**Minor (1)**

- `#0` link  - **text**: Glitch Blog logo link has neither text nor caption although the wordmark 'Glitch Blog' is drawn; add caption 'Glitch Blog'

**No label at all**

- card images of the three bottom-row cards (448,993,776,1080; 796,993,1124,1080; 1144,993,1472,1080) have no image label, unlike cards 9-12 which have images 16-19
- magnifier icon right of 'Search' (about 1455,63,1471,82), inside link 2

## web_grubhub_01

Grubhub · 14 labels · Clean: all 14 labels are on the right element with right type, box and text.

**Minor (1)**

- `#0` link  - **text**: GRUBHUB logo link has neither text nor caption although the wordmark 'GRUBHUB' is drawn; add caption 'GRUBHUB'

**No label at all**

- hero burger photo on the right of the banner (about 1050,78,1920,636) has no image label, while the two card photos and the QR code do

## web_mui_dashboard_02

MUI Dashboard · 65 labels · Accurate text and types; only systematic issue is form fields boxed inside their drawn frame.

**Minor (1)**

- `#13` checkbox "yes" - **caption**: caption 'yes' is the checkbox's DOM value, not a description (and the box is unchecked); should be 'Use this address for payment details'

**Patterns**

- `input_boxed_as_inner_text_area` (8): #5, #6, #7, #8, #9, #10, #11, #12


## web_netlify_02

Netlify · 19 labels · Small page, labels accurate; boxes on the inline file/folder links and icons fit well.

**Minor (1)**

- `#1` button "start from an example" - **text**: inline 'start from an example' control carries the words as text, but the same words are already in text line 14 ('folder, or start from an example.'); like sibling links 16/17 it should have empty text and the name as caption


## web_penpot_01

Penpot · 55 labels · Accurate; nav, hero text, cookie banner and the mockup's visible text are boxed and transcribed correctly.

**Minor (1)**

- `#14` image  - **box**: hero image box (192,1150-2688,1800) includes ~200px of blank gradient above and ~80-120px beside the drawn app-window mockup, which occupies about 273,1348-2564,1800

**Patterns**

- `button_styled_link` (4): #3, #4, #7, #8

**No label at all**

- inside the hero mockup, the Penpot logo icon at about 323,1430-371,1492 has no label although neighbouring mockup icons (35, 36) do
- inside the hero mockup, the round user photo avatar at about 2060,1403-2095,1445 (left of 'JD') has no label

## web_python_docs_03

Python Docs · 200 labels · Very clean; all 73 function links, their text lines and letter headers fit. Collapse-sidebar control is correctly an interactable icon here (unlike python_docs_01/02).

**Minor (1)**

- `#96` text "The Python interpreter has a number of functions and types built into it that are always available. They are list-" - **box**: Box ends at x=2349 just before the trailing soft hyphen of 'list-' (drawn at about x 2350-2363); text includes the hyphen, so extend the box right by ~15px.

**Patterns**

- `select_as_button` (3): #5, #6, #12


## web_rust_playground_01

Rust Playground · 30 labels · Clean: toolbar buttons, code lines, notification text and buttons all boxed and transcribed correctly.

**Minor (1)**

- `#29` input "fn main() {" - **caption**: caption is the first line of the code ("fn main() {") rather than a description of the element; should be something like "code editor"


## web_youtube_01

YouTube · 46 labels · Correct throughout: rows boxed as full rows, text exact, types and interactable right.

**Minor (1)**

- `#1` link  - **box**: logo link box (112,0)-(358,112) is much looser than the YouTube logo it wraps (image 22 at 144,36-330,76) and runs to the top screen edge


## web_bootstrap_examples_01

Bootstrap Examples · 73 labels · No wrong labels found: sidebar links, buttons, table cells and theme toggle are all correct; only icons inside rows and chart axis text are unlabeled.

**No label at all**

- sidebar row icons (house, file, cart, people, graph, puzzle, document x4, gear, door) at x 32-68 inside links 1-6 and 8-13 have no icon labels
- calendar icon inside the 'This week' button (about 2614,158,2646,190)
- chart axis text inside image 17 (26,000 ... 12,000 and Sunday ... Saturday) has no text labels

## web_bootstrap_examples_04

Bootstrap Examples · 42 labels · No wrong labels found: header, hero text, card images, text lines and View/Edit buttons are all correct.

**Patterns**

- `button_styled_link` (2): #2, #3

**No label at all**

- camera icon inside the Album brand link (about 146,38,186,74)

## web_cdc_01

CDC · 26 labels · All 26 labels correct: boxes, types, text and link/text pairing check out.


## web_clickup_01

ClickUp · 70 labels · Every existing label is correct; the embedded product mock is only partly covered (text and 6 top-bar icons labeled, the rest of its icons/avatars unlabeled).

**No label at all**

- product-mock sidebar icons above Home / Spaces / Chat / Brain / Apps (e.g. Home icon ~400,1100-460,1145)
- priority flag icons left of Normal / High / Low (e.g. ~1496,1395-1520,1420)
- task status circle icons left of each task name (e.g. ~606,1392-634,1420) and the group collapse chevrons (~530,1325)
- assignee avatars in the task rows (~1206,1380-1254,1430) and chat avatars for Jake / Sarah (~1810,1566-1866,1622)
- workspace logo left of 'Mango Inc.' (~390,1004-426,1040) and the '#' channel icon left of 'atlas-launch' (~1813,1097-1840,1124)

## web_microsoft_02

Microsoft · 62 labels · Accurate; every box, text and caption checks out. Only open question is link vs button typing of button-shaped anchors.

**Patterns**

- `button_styled_link` (8): #7, #13, #14, #15, #16, #17, #18, #26


## web_observable_01

Observable · 131 labels · Boxes and text are accurate throughout. Notebook thumbnails carry only a link label (no image label), which differs from other pages but is not wrong by itself.

**Patterns**

- `button_styled_link` (5): #5, #6, #7, #8, #9
- `link_text_duplicates_text_line` (11): #19, #23, #26, #29, #32, #35, #38, #41, #44, #48, #51


## web_photopea_01

Photopea · 25 labels · All 25 labels correct: boxes fit, types and text match the drawn page.


## web_pinterest_01

Pinterest · 21 labels · All 21 labels on the login modal are correct; only the two decorative icons inside the Google and QR buttons are unlabeled.

**No label at all**

- Google 'G' logo inside the 'Continue with Google' button (about 1072,284-1112,324)
- QR-code icon inside the 'Continue with QR code' button (about 1072,396-1112,436)

## web_python_docs_02

Python Docs · 90 labels · Clean; every link and text line fits. Only the sidebar collapse control is mislabeled.

**Patterns**

- `disabled_interactable` (1): #57
- `select_as_button` (3): #3, #4, #8


## web_react_docs_01

React Docs · 64 labels · All 64 labels fit and read correctly. The search bar (id 2) is typed button, which matches the DOM though it looks like a search field - owner's call.

**Patterns**

- `icon_as_button` (1): #0
- `icon_hit_area_box` (3): #7, #8, #9

**No label at all**

- copy icon inside the 'Copy page' button (about 2322,180-2352,210)
- expand/collapse chevrons at the right of the sidebar rows (x about 1160-1200 in each of rows 10, 13-19) - arguably part of the row

## web_react_docs_02

React Docs · 99 labels · All 99 labels fit and read correctly. Search bar (id 2) typed button as in react_docs_01.

**Patterns**

- `icon_as_button` (1): #0
- `icon_hit_area_box` (3): #7, #8, #9

**No label at all**

- copy icon inside the 'Copy page' button (about 2322,180-2352,210)
- expand chevron at the right of the 'Hooks' sidebar row (about 1160-1200, 268-296) - arguably part of the row
