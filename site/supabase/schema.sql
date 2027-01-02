-- 知识库文章统计表：阅读人数与点赞数
create table if not exists public.kb_stats (
  slug text primary key,
  views integer not null default 0 check (views >= 0),
  likes integer not null default 0 check (likes >= 0),
  updated_at timestamptz not null default now()
);

-- 不开放直接读写，只能通过下方 security definer 函数访问
alter table public.kb_stats enable row level security;

create or replace function public.kb_get_stats(p_slug text)
returns setof public.kb_stats
language sql
security definer
set search_path = public
as $$
  select *
  from public.kb_stats
  where slug = p_slug
  limit 1;
$$;

create or replace function public.kb_increment_view(p_slug text)
returns setof public.kb_stats
language plpgsql
security definer
set search_path = public
as $$
begin
  if p_slug is null or length(trim(p_slug)) = 0 or length(p_slug) > 300 then
    raise exception 'invalid slug';
  end if;

  return query
  insert into public.kb_stats as s (slug, views, likes)
  values (p_slug, 1, 0)
  on conflict (slug) do update
    set views = s.views + 1,
        updated_at = now()
  returning s.*;
end;
$$;

create or replace function public.kb_set_like(p_slug text, p_delta integer)
returns setof public.kb_stats
language plpgsql
security definer
set search_path = public
as $$
begin
  if p_slug is null or length(trim(p_slug)) = 0 or length(p_slug) > 300 then
    raise exception 'invalid slug';
  end if;
  if p_delta not in (-1, 1) then
    raise exception 'invalid delta';
  end if;

  return query
  insert into public.kb_stats as s (slug, views, likes)
  values (p_slug, 0, greatest(p_delta, 0))
  on conflict (slug) do update
    set likes = greatest(s.likes + p_delta, 0),
        updated_at = now()
  returning s.*;
end;
$$;

grant usage on schema public to anon, authenticated;
grant execute on function public.kb_get_stats(text) to anon, authenticated;
grant execute on function public.kb_increment_view(text) to anon, authenticated;
grant execute on function public.kb_set_like(text, integer) to anon, authenticated;
